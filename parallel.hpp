#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <functional>
#include <stdexcept>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

// User-mapped types, matching the declarations in parallel/main.loc. Field and
// tag order are the wire contract: a record is positional and a constructor's
// tag is its position, so reordering either here silently misreads values.
enum class ParChunking : uint8_t { EvenChunks = 0, ShrinkingChunks = 1, FixedChunks = 2 };
enum class ParOrder : uint8_t { InputOrder = 0, ArrivalOrder = 1 };

struct ParOpts {
    std::optional<int> workers;
    std::optional<int> chunkSize;
    ParChunking chunking;
    ParOrder order;
    std::optional<int> inflight;
};

#ifndef MORLOC_PAR_RUN
#error "parallel-cpp needs a morloc C++ pool build, whose morloc_pch.hpp declares mlc::par_run"
#endif

namespace mlcpar {

using Span = std::pair<std::size_t, std::size_t>;

// A worker thread with the same stack on every platform. std::thread takes
// the platform default for a secondary thread: the stack rlimit (8 MiB) on
// Linux but 512 KiB on macOS, so a mapped function recursing deeply enough
// passes on Linux and overflows only on macOS. This uses the stack rlimit,
// or 8 MiB when it is unlimited or unknown, everywhere.
class Thread {
  public:
    template <class F>
    explicit Thread(F f) {
        auto* body = new std::function<void()>(std::move(f));
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, stack_size());
        int rc = pthread_create(&tid_, &attr, &Thread::start, body);
        pthread_attr_destroy(&attr);
        if (rc != 0) {
            delete body;
            throw std::runtime_error("cannot start a worker thread");
        }
        joinable_ = true;
    }
    Thread(Thread&& o) noexcept : tid_(o.tid_), joinable_(o.joinable_) { o.joinable_ = false; }
    Thread(const Thread&) = delete;
    Thread& operator=(const Thread&) = delete;
    ~Thread() { join(); }

    bool joinable() const { return joinable_; }
    void join() {
        if (joinable_) {
            pthread_join(tid_, nullptr);
            joinable_ = false;
        }
    }

  private:
    static void* start(void* arg) {
        std::unique_ptr<std::function<void()>> body(static_cast<std::function<void()>*>(arg));
        (*body)();
        return nullptr;
    }
    static std::size_t stack_size() {
        const std::size_t fallback = std::size_t(8) << 20;
        struct rlimit rl;
        if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur >= (1u << 20)) {
            return static_cast<std::size_t>(rl.rlim_cur);
        }
        return fallback;
    }
    pthread_t tid_{};
    bool joinable_ = false;
};

inline std::size_t positive_or(const std::optional<int>& v, std::size_t fallback) {
    if (v.has_value() && *v > 0) return static_cast<std::size_t>(*v);
    return fallback;
}

// A count written as ASCII digits with optional spaces around it, or 0 when
// the text is anything else or above 2^63 - 1.
inline std::uint64_t parse_count(const std::string& text) {
    const std::size_t lo = text.find_first_not_of(' ');
    if (lo == std::string::npos) return 0;
    const std::size_t hi = text.find_last_not_of(' ') + 1;
    std::uint64_t v = 0;
    for (std::size_t i = lo; i < hi; ++i) {
        const char c = text[i];
        if (c < '0' || c > '9') return 0;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (static_cast<std::uint64_t>(INT64_MAX) - d) / 10) return 0;
        v = v * 10 + d;
    }
    return v;
}

// The CPUs this process may run on: its affinity mask, limited by any cgroup
// CPU quota, as the runtime reads it at most once a second (WPOOL-11).
inline std::size_t available_cpus() {
    return morloc_available_cpus();
}

// `workers`, else MORLOC_THREADS, else the available CPUs. The rule is
// specified on `ParOpts.workers` in parallel/main.loc.
inline std::size_t worker_count(const ParOpts& opts) {
    if (opts.workers.has_value() && *opts.workers > 0) return static_cast<std::size_t>(*opts.workers);
    if (const char* v = std::getenv("MORLOC_THREADS")) {
        const std::uint64_t k = parse_count(v);
        if (k > 0) return static_cast<std::size_t>(k);
    }
    return available_cpus();
}

// Split [0, n) into work units per the requested schedule, for `workers`
// workers. Identical in shape to the Python backend's `_ranges`, and
// deliberately so: the schedule is part of the module's meaning, not of any
// one language's implementation.
inline std::vector<Span> ranges(std::size_t n, const ParOpts& opts, std::size_t workers) {
    std::vector<Span> out;
    if (n == 0) return out;
    const std::size_t w = std::max<std::size_t>(1, workers);

    if (opts.chunking == ParChunking::EvenChunks) {
        const std::size_t size = (n + w - 1) / w;
        for (std::size_t i = 0; i < n; i += size) out.emplace_back(i, std::min(i + size, n));
        return out;
    }

    if (opts.chunking == ParChunking::FixedChunks) {
        const std::size_t size = std::max<std::size_t>(1, positive_or(opts.chunkSize, 1));
        for (std::size_t i = 0; i < n; i += size) out.emplace_back(i, std::min(i + size, n));
        return out;
    }

    // Shrinking (factoring): each round deals w units of half the remaining
    // work, so early units are large and the tail is single elements.
    std::size_t lo = 0;
    while (lo < n) {
        const std::size_t size = std::max<std::size_t>(1, (n - lo) / (2 * w));
        for (std::size_t k = 0; k < w && lo < n; ++k) {
            const std::size_t hi = std::min(lo + size, n);
            out.emplace_back(lo, hi);
            lo = hi;
        }
    }
    return out;
}

inline std::vector<Span> ranges(std::size_t n, const ParOpts& opts) {
    return ranges(n, opts, n < 2 ? 1 : worker_count(opts));
}

// Run `body(span_index)` over every span on up to `workers` threads that pull
// from a shared cursor -- which is what makes a shrinking schedule dynamic
// rather than merely uneven.
//
// Every worker body is wrapped: an exception escaping a thread's function
// calls std::terminate, which would take the whole pool down and report a
// crash instead of the user's error. The first failure is rethrown on the
// calling thread once the workers have joined.
template <class Body>
inline void run_spans(std::size_t workers, std::size_t nspans, Body body) {
    if (nspans == 0) return;
    if (nspans == 1 || workers <= 1) {
        for (std::size_t i = 0; i < nspans; ++i) body(i);
        return;
    }
    // The runtime's helpers (WPOOL-1), unless MORLOC_PAR_POOL=0.
    if (mlc::par_enabled()) {
        mlc::par_run(nspans, std::min(workers, nspans),
                     [](void* c, std::size_t i) { (*static_cast<Body*>(c))(i); }, &body);
        return;
    }

    const std::size_t nthreads = std::min(std::max<std::size_t>(1, workers), nspans);
    std::atomic<std::size_t> cursor{0};
    std::atomic<bool> stop{false};
    std::exception_ptr first;
    std::mutex first_mtx;

    auto worker = [&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            const std::size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
            if (i >= nspans) return;
            try {
                body(i);
            } catch (...) {
                stop.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(first_mtx);
                if (!first) first = std::current_exception();
                return;
            }
        }
    };

    // A failure to start a thread stops the ones already running before it
    // propagates; joining them unstopped would wait for all the work.
    std::vector<Thread> threads;
    threads.reserve(nthreads - 1);
    try {
        for (std::size_t t = 0; t + 1 < nthreads; ++t) threads.emplace_back(worker);
    } catch (...) {
        stop.store(true, std::memory_order_relaxed);
        for (auto& t : threads) t.join();
        throw;
    }
    worker();
    for (auto& t : threads) t.join();
    if (first) std::rethrow_exception(first);
}

template <class Body>
inline void run_spans(const ParOpts& opts, std::size_t nspans, Body body) {
    run_spans(nspans < 2 ? std::size_t(1) : worker_count(opts), nspans, std::move(body));
}

template <class T>
inline std::vector<T> flatten(std::vector<std::vector<T>>& parts) {
    std::size_t total = 0;
    for (const auto& p : parts) total += p.size();
    std::vector<T> out;
    out.reserve(total);
    for (auto& p : parts) {
        out.insert(out.end(), std::make_move_iterator(p.begin()), std::make_move_iterator(p.end()));
        std::vector<T>().swap(p);
    }
    return out;
}

}  // namespace mlcpar

template <class F, class A>
auto pmapWith(const ParOpts& opts, F f, const std::vector<A>& xs)
    -> std::vector<std::decay_t<std::invoke_result_t<F, const A&>>> {
    using B = std::decay_t<std::invoke_result_t<F, const A&>>;
    const std::size_t w = xs.size() < 2 ? 1 : mlcpar::worker_count(opts);
    const auto spans = mlcpar::ranges(xs.size(), opts, w);
    std::vector<std::vector<B>> parts(spans.size());
    mlcpar::run_spans(w, spans.size(), [&](std::size_t i) {
        const auto [lo, hi] = spans[i];
        parts[i].reserve(hi - lo);
        for (std::size_t j = lo; j < hi; ++j) parts[i].emplace_back(f(xs[j]));
    });
    return mlcpar::flatten(parts);
}

template <class F, class A>
auto pconcatMapWith(const ParOpts& opts, F f, const std::vector<A>& xs)
    -> std::decay_t<std::invoke_result_t<F, const A&>> {
    using Out = std::decay_t<std::invoke_result_t<F, const A&>>;
    const std::size_t w = xs.size() < 2 ? 1 : mlcpar::worker_count(opts);
    const auto spans = mlcpar::ranges(xs.size(), opts, w);
    std::vector<Out> parts(spans.size());
    mlcpar::run_spans(w, spans.size(), [&](std::size_t i) {
        const auto [lo, hi] = spans[i];
        for (std::size_t j = lo; j < hi; ++j) {
            Out piece = f(xs[j]);
            parts[i].insert(parts[i].end(),
                            std::make_move_iterator(piece.begin()),
                            std::make_move_iterator(piece.end()));
        }
    });
    return mlcpar::flatten(parts);
}

template <class P, class A>
inline std::vector<A> pfilterWith(const ParOpts& opts, P pred, const std::vector<A>& xs) {
    const std::size_t w = xs.size() < 2 ? 1 : mlcpar::worker_count(opts);
    const auto spans = mlcpar::ranges(xs.size(), opts, w);
    // The predicate runs in parallel; the compaction is a sequential pass, so
    // the surviving elements keep their input order without a merge step.
    std::vector<char> keep(xs.size(), 0);
    mlcpar::run_spans(w, spans.size(), [&](std::size_t i) {
        const auto [lo, hi] = spans[i];
        for (std::size_t j = lo; j < hi; ++j) keep[j] = pred(xs[j]) ? 1 : 0;
    });
    std::vector<A> out;
    for (std::size_t j = 0; j < xs.size(); ++j) {
        if (keep[j]) out.push_back(xs[j]);
    }
    return out;
}

// An owned input: survivors are moved, not copied, into the result, so `A`
// needs a move constructor and no assignment.
template <class P, class A>
    requires std::is_move_constructible_v<A>
inline std::vector<A> pfilterWith(const ParOpts& opts, P pred, std::vector<A>&& input) {
    std::vector<A> xs = std::move(input);
    const std::size_t w = xs.size() < 2 ? 1 : mlcpar::worker_count(opts);
    const auto spans = mlcpar::ranges(xs.size(), opts, w);
    std::vector<char> keep(xs.size(), 0);
    mlcpar::run_spans(w, spans.size(), [&](std::size_t i) {
        const auto [lo, hi] = spans[i];
        for (std::size_t j = lo; j < hi; ++j) keep[j] = pred(std::as_const(xs[j])) ? 1 : 0;
    });
    std::size_t kept = 0;
    for (char k : keep) kept += static_cast<std::size_t>(k);
    std::vector<A> out;
    out.reserve(kept);
    for (std::size_t j = 0; j < xs.size(); ++j) {
        if (keep[j]) out.push_back(std::move(xs[j]));
    }
    return out;
}

namespace mlcpar {

// The blocks of `pfoldMapBlocks` over n elements are [k * size, (k + 1) *
// size) cut at n, with size = ceil(n / max_fold_blocks): they depend on n
// alone. The Python and Rust backends use the same blocks.
inline constexpr std::size_t max_fold_blocks = 256;

inline std::size_t fold_block_size(std::size_t n) {
    return (n + max_fold_blocks - 1) / max_fold_blocks;
}

// The schedule's work units over `nblocks` blocks of `bsize` elements.
// `chunkSize` counts elements, so a fixed unit holds ceil(chunkSize / bsize)
// blocks.
inline std::vector<Span> block_units(std::size_t nblocks, std::size_t bsize, const ParOpts& opts,
                                     std::size_t w) {
    ParOpts o = opts;
    if (o.chunking == ParChunking::FixedChunks) {
        const std::size_t c = positive_or(opts.chunkSize, 1);
        o.chunkSize = static_cast<int>((c + bsize - 1) / bsize);
    }
    return ranges(nblocks, o, w);
}

}  // namespace mlcpar

// Map every element of a block into a block-local list and fold it with one
// `mconcat`, the blocks in parallel; then fold the block results in order.
template <class F, class C, class A>
auto pfoldMapBlocks(const ParOpts& opts, F f, C mconcat, const std::vector<A>& xs)
    -> std::decay_t<std::invoke_result_t<F, const A&>> {
    using M = std::decay_t<std::invoke_result_t<F, const A&>>;
    const std::size_t n = xs.size();
    if (n == 0) return mconcat(std::vector<M>());
    const std::size_t bsize = mlcpar::fold_block_size(n);
    const std::size_t nblocks = (n + bsize - 1) / bsize;
    const std::size_t w = n < 2 ? 1 : mlcpar::worker_count(opts);
    const auto units = mlcpar::block_units(nblocks, bsize, opts, w);
    std::vector<std::optional<M>> folded(nblocks);
    mlcpar::run_spans(w, units.size(), [&](std::size_t u) {
        for (std::size_t b = units[u].first; b < units[u].second; ++b) {
            const std::size_t lo = b * bsize;
            const std::size_t hi = std::min(lo + bsize, n);
            std::vector<M> ms;
            ms.reserve(hi - lo);
            for (std::size_t j = lo; j < hi; ++j) ms.emplace_back(f(xs[j]));
            folded[b].emplace(mconcat(std::move(ms)));
        }
    });
    std::vector<M> blocks;
    blocks.reserve(nblocks);
    for (auto& m : folded) blocks.push_back(std::move(*m));
    return mconcat(std::move(blocks));
}

// Streams
// -------
//
// A stream stage is a pipeline. The calling thread pulls batches and sinks
// results -- the source and sink are morloc closures bound to this thread's
// call -- while a set of worker threads started once per stage maps work
// units. `inflight` counts units dispatched and not yet delivered, so it bounds
// the reorder buffer as well as the queue.
//
// Every exit path, including an exception from the pull, the sink or a
// combine, stops and joins the workers before leaving: a worker left running
// would read data the caller has already released.

namespace mlcpar {

inline std::size_t inflight_limit(const ParOpts& opts, std::size_t w) {
    return std::max<std::size_t>(1, positive_or(opts.inflight, 2 * w));
}

template <class A, class Out>
class StreamWorkers {
public:
    struct Unit {
        std::size_t seq;
        std::shared_ptr<const std::vector<A>> batch;
        std::size_t lo;
        std::size_t hi;
    };
    struct Done {
        std::size_t seq;
        Out out;
        std::exception_ptr error;
    };

    template <class Compute>
    StreamWorkers(std::size_t n, Compute compute) {
        threads_.reserve(n);
        try {
            for (std::size_t t = 0; t < n; ++t) {
                threads_.emplace_back([this, compute]() { run(compute); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~StreamWorkers() { shutdown(); }

    void submit(Unit u) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            work_.push_back(std::move(u));
        }
        work_cv_.notify_one();
    }

    // Block until at least one unit has completed, and take every completed one.
    std::vector<Done> wait_done() {
        std::unique_lock<std::mutex> lk(mtx_);
        done_cv_.wait(lk, [this] { return !done_.empty(); });
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }

    // Queued units not yet started are skipped once this is set.
    void abandon() { stop_.store(true, std::memory_order_relaxed); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            closing_ = true;
        }
        stop_.store(true, std::memory_order_relaxed);
        work_cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

private:
    template <class Compute>
    void run(Compute compute) {
        for (;;) {
            Unit u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                work_cv_.wait(lk, [this] { return closing_ || !work_.empty(); });
                if (work_.empty()) return;
                u = std::move(work_.front());
                work_.pop_front();
            }
            Done d{u.seq, Out{}, nullptr};
            if (!stop_.load(std::memory_order_relaxed)) {
                try {
                    d.out = compute(*u.batch, u.lo, u.hi);
                } catch (...) {
                    d.error = std::current_exception();
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                done_.push_back(std::move(d));
            }
            done_cv_.notify_one();
        }
    }

    std::vector<Thread> threads_;
    std::mutex mtx_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::deque<Unit> work_;
    std::vector<Done> done_;
    bool closing_ = false;
    std::atomic<bool> stop_{false};
};

// Run a stream stage. `compute(batch, lo, hi)` maps one unit; `deliver`
// receives each non-empty unit result, in input order when `ordered`.
// Returns {true, ""} at end of stream or {false, msg} after a read failure,
// once every dispatched unit has been delivered. A failure in a unit or in
// `deliver` propagates.
template <class A, class Out, class Pull, class Compute, class Deliver>
std::tuple<bool, std::string> pipeline(const ParOpts& opts, Pull& pull, Compute compute,
                                       Deliver deliver, bool ordered) {
    const std::size_t w = worker_count(opts);

    if (w <= 1) {
        for (;;) {
            auto [ok, msg, xs] = pull();
            if (!ok) return {false, msg};
            if (xs.empty()) return {true, std::string()};
            for (const auto& [lo, hi] : ranges(xs.size(), opts, w)) {
                Out ys = compute(xs, lo, hi);
                if (!ys.empty()) deliver(std::move(ys));
            }
        }
    }

    using Workers = StreamWorkers<A, Out>;
    Workers workers(w, compute);
    const std::size_t limit = inflight_limit(opts, w);

    std::shared_ptr<const std::vector<A>> batch;
    std::vector<Span> spans;
    std::size_t span_i = 0;
    bool reading = true;
    std::tuple<bool, std::string> status{true, std::string()};
    std::exception_ptr failure;
    std::size_t next_seq = 0, next_out = 0, running = 0, undelivered = 0;
    std::map<std::size_t, Out> held;

    for (;;) {
        while (reading && !failure && undelivered < limit) {
            if (span_i == spans.size()) {
                auto [ok, msg, xs] = pull();
                if (!ok) {
                    reading = false;
                    status = {false, msg};
                    break;
                }
                if (xs.empty()) {
                    reading = false;
                    break;
                }
                batch = std::make_shared<const std::vector<A>>(std::move(xs));
                spans = ranges(batch->size(), opts, w);
                span_i = 0;
            }
            const auto [lo, hi] = spans[span_i++];
            workers.submit({next_seq++, batch, lo, hi});
            ++running;
            ++undelivered;
        }

        if (running == 0) break;

        for (auto& d : workers.wait_done()) {
            --running;
            if (d.error) {
                if (!failure) failure = d.error;
                workers.abandon();
                continue;
            }
            if (failure) continue;
            if (ordered) {
                held.emplace(d.seq, std::move(d.out));
                for (auto it = held.find(next_out); it != held.end(); it = held.find(next_out)) {
                    Out ys = std::move(it->second);
                    held.erase(it);
                    ++next_out;
                    --undelivered;
                    if (!ys.empty()) deliver(std::move(ys));
                }
            } else {
                --undelivered;
                if (!d.out.empty()) deliver(std::move(d.out));
            }
        }
    }

    workers.shutdown();
    if (failure) std::rethrow_exception(failure);
    return status;
}

template <class Pull>
using pulled_batch_t = std::decay_t<decltype(std::get<2>(std::declval<Pull&>()()))>;

}  // namespace mlcpar

template <class F, class Pull, class Sink>
std::tuple<bool, std::string> psconcatMapNative(const ParOpts& opts, F f, Pull pull, Sink sink) {
    using Batch = mlcpar::pulled_batch_t<Pull>;
    using A = typename Batch::value_type;
    using Out = std::decay_t<std::invoke_result_t<F, const A&>>;
    auto compute = [f](const std::vector<A>& xs, std::size_t lo, std::size_t hi) {
        Out out;
        for (std::size_t j = lo; j < hi; ++j) {
            Out piece = f(xs[j]);
            out.insert(out.end(), std::make_move_iterator(piece.begin()),
                       std::make_move_iterator(piece.end()));
        }
        return out;
    };
    auto deliver = [&sink](Out ys) { sink(std::move(ys)); };
    return mlcpar::pipeline<A, Out>(opts, pull, compute, deliver, opts.order == ParOrder::InputOrder);
}

template <class F, class Pull, class Sink>
std::tuple<bool, std::string> psmapNative(const ParOpts& opts, F f, Pull pull, Sink sink) {
    using Batch = mlcpar::pulled_batch_t<Pull>;
    using A = typename Batch::value_type;
    using Out = std::vector<std::decay_t<std::invoke_result_t<F, const A&>>>;
    auto compute = [f](const std::vector<A>& xs, std::size_t lo, std::size_t hi) {
        Out out;
        out.reserve(hi - lo);
        for (std::size_t j = lo; j < hi; ++j) out.emplace_back(f(xs[j]));
        return out;
    };
    auto deliver = [&sink](Out ys) { sink(std::move(ys)); };
    return mlcpar::pipeline<A, Out>(opts, pull, compute, deliver, opts.order == ParOrder::InputOrder);
}

template <class P, class Pull, class Sink>
std::tuple<bool, std::string> psfilterNative(const ParOpts& opts, P pred, Pull pull, Sink sink) {
    using Batch = mlcpar::pulled_batch_t<Pull>;
    using A = typename Batch::value_type;
    using Out = std::vector<A>;
    auto compute = [pred](const std::vector<A>& xs, std::size_t lo, std::size_t hi) {
        Out out;
        for (std::size_t j = lo; j < hi; ++j) {
            if (pred(xs[j])) out.push_back(xs[j]);
        }
        return out;
    };
    auto deliver = [&sink](Out ys) { sink(std::move(ys)); };
    return mlcpar::pipeline<A, Out>(opts, pull, compute, deliver, opts.order == ParOrder::InputOrder);
}

// The fold always consumes results in input order, whatever `order` asks: a
// fixed fold order is what makes the answer schedule-independent.
template <class C, class Acc, class F, class Pull>
std::tuple<bool, std::string, Acc> psfoldNative(const ParOpts& opts, C combine, Acc identity, F f,
                                                 Pull pull) {
    using Batch = mlcpar::pulled_batch_t<Pull>;
    using A = typename Batch::value_type;
    using B = std::decay_t<std::invoke_result_t<F, const A&>>;
    using Out = std::vector<B>;
    auto compute = [f](const std::vector<A>& xs, std::size_t lo, std::size_t hi) {
        Out out;
        out.reserve(hi - lo);
        for (std::size_t j = lo; j < hi; ++j) out.emplace_back(f(xs[j]));
        return out;
    };
    Acc acc = std::move(identity);
    auto deliver = [&](Out ys) {
        for (auto& y : ys) acc = combine(std::move(acc), std::move(y));
    };
    auto [ok, msg] = mlcpar::pipeline<A, Out>(opts, pull, compute, deliver, true);
    return {ok, msg, std::move(acc)};
}


// Reductions
// ----------
//
// Units own their elements: each batch is cut by the schedule and its pieces
// moved out, so a summarize that takes a whole list needs no copy. A unit's
// span is its range of stream indices. The calling thread pulls, dispatches
// and delivers; workers only summarize.

namespace mlcpar {

// Summaries merged in stream order as a binary counter: two adjacent results
// of equal rank merge into one of the next rank, so each summary takes part
// in O(log n) merges. Only associativity is used.
template <class B>
class Merges {
public:
    template <class G>
    void push(const G& merge, B b) {
        std::uint32_t r = 0;
        while (!stack_.empty() && stack_.back().first == r) {
            b = merge(stack_.back().second, b);
            stack_.pop_back();
            ++r;
        }
        stack_.emplace_back(r, std::move(b));
    }

    template <class G>
    B finish(const G& merge, B empty) {
        if (stack_.empty()) return empty;
        B acc = std::move(stack_[0].second);
        for (std::size_t i = 1; i < stack_.size(); ++i) acc = merge(acc, stack_[i].second);
        return acc;
    }

private:
    std::vector<std::pair<std::uint32_t, B>> stack_;
};

// Cut a batch into the schedule's units for `w` workers, moving the elements.
template <class A>
std::vector<std::vector<A>> cut(std::vector<A>&& xs, const ParOpts& opts, std::size_t w) {
    std::vector<std::vector<A>> out;
    for (const auto& [lo, hi] : ranges(xs.size(), opts, w)) {
        out.emplace_back(std::make_move_iterator(xs.begin() + lo), std::make_move_iterator(xs.begin() + hi));
    }
    return out;
}

// Run `compute(offset, unit)` over the units of every batch on worker threads
// and hand each result to `deliver` in stream order, on the calling thread.
// Reads at most `limit` elements when it is positive. Returns {true, ""} at
// the end of the stream or {false, msg} after a read failure, once every
// dispatched unit has been delivered. A failure in a unit or in `deliver`
// propagates.
template <class A, class C, class Pull, class Compute, class Deliver>
std::tuple<bool, std::string> reduce_units(const ParOpts& opts, std::int64_t limit, Pull& pull, Compute compute,
                                        Deliver deliver) {
    const std::size_t w = worker_count(opts);
    std::size_t left = limit > 0 ? static_cast<std::size_t>(limit) : SIZE_MAX;
    std::uint64_t offset = 0;
    std::tuple<bool, std::string> status{true, std::string()};
    auto next = [&]() -> std::optional<std::vector<A>> {
        if (left == 0) return std::nullopt;
        auto r = pull();
        if (!std::get<0>(r)) {
            status = {false, std::get<1>(r)};
            return std::nullopt;
        }
        auto& xs = std::get<2>(r);
        if (xs.empty()) return std::nullopt;
        if (xs.size() > left) xs.resize(left);
        left -= xs.size();
        return std::move(xs);
    };

    if (w <= 1) {
        while (auto xs = next()) {
            for (auto& unit : cut(std::move(*xs), opts, w)) {
                const std::size_t n = unit.size();
                deliver(compute(offset, unit));
                offset += n;
            }
        }
        return status;
    }

    auto unit_compute = [compute](const std::vector<A>& unit, std::size_t lo, std::size_t) {
        return std::optional<C>(compute(static_cast<std::uint64_t>(lo), unit));
    };
    using Workers = StreamWorkers<A, std::optional<C>>;
    Workers workers(w, unit_compute);
    const std::size_t cap = inflight_limit(opts, w);

    std::deque<std::vector<A>> units;
    bool reading = true;
    std::exception_ptr failure;
    std::size_t next_seq = 0, next_out = 0, running = 0;
    std::map<std::size_t, C> held;
    for (;;) {
        while (!failure && next_seq - next_out < cap) {
            if (units.empty()) {
                if (!reading) break;
                auto xs = next();
                if (!xs) {
                    reading = false;
                    break;
                }
                for (auto& u : cut(std::move(*xs), opts, w)) units.push_back(std::move(u));
                if (units.empty()) continue;
            }
            auto unit = std::make_shared<const std::vector<A>>(std::move(units.front()));
            units.pop_front();
            const std::size_t n = unit->size();
            workers.submit({next_seq++, unit, static_cast<std::size_t>(offset), static_cast<std::size_t>(offset + n)});
            offset += n;
            ++running;
        }
        if (running == 0) break;
        for (auto& d : workers.wait_done()) {
            --running;
            if (d.error) {
                if (!failure) failure = d.error;
                workers.abandon();
                continue;
            }
            if (failure || !d.out) continue;
            held.emplace(d.seq, std::move(*d.out));
            for (auto it = held.find(next_out); it != held.end() && !failure; it = held.find(next_out)) {
                C c = std::move(it->second);
                held.erase(it);
                ++next_out;
                try {
                    deliver(std::move(c));
                } catch (...) {
                    failure = std::current_exception();
                    workers.abandon();
                }
            }
        }
    }
    workers.shutdown();
    if (failure) std::rethrow_exception(failure);
    return status;
}

}  // namespace mlcpar

template <class F, class G, class Pull>
auto psreduceNative(const ParOpts& opts, std::int64_t limit, F summarize, G merge, Pull pull) {
    using A = typename mlcpar::pulled_batch_t<Pull>::value_type;
    using B = std::decay_t<decltype(summarize(std::vector<A>{}))>;
    B empty = summarize(std::vector<A>{});
    mlcpar::Merges<B> acc;
    auto [ok, msg] = mlcpar::reduce_units<A, B>(
        opts, limit, pull, [summarize](std::uint64_t, const std::vector<A>& xs) { return summarize(xs); },
        [&](B b) { acc.push(merge, std::move(b)); });
    return std::tuple<bool, std::string, B>(ok, msg, acc.finish(merge, std::move(empty)));
}

template <class F, class G, class E, class Pull>
auto psreduceIndexedNative(const ParOpts& opts, F summarize, G merge, E effect, Pull pull) {
    using A = typename mlcpar::pulled_batch_t<Pull>::value_type;
    using C = std::decay_t<decltype(summarize(std::uint64_t{0}, std::vector<A>{}))>;
    using B = std::decay_t<std::tuple_element_t<0, C>>;
    B empty = std::get<0>(summarize(std::uint64_t{0}, std::vector<A>{}));
    mlcpar::Merges<B> acc;
    auto [ok, msg] = mlcpar::reduce_units<A, C>(
        opts, 0, pull, [summarize](std::uint64_t at, const std::vector<A>& xs) { return summarize(at, xs); },
        [&](C c) {
            effect(std::get<1>(c));
            acc.push(merge, std::move(std::get<0>(c)));
        });
    return std::tuple<bool, std::string, B>(ok, msg, acc.finish(merge, std::move(empty)));
}
