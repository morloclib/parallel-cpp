// Unit tests of parallel.hpp that a morloc program cannot express: copy
// counts, element types without copy or assignment, and the worker count.
// Build and run with `make unit`.

#include "../parallel.hpp"

#include <atomic>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

static int failures = 0;
static int checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        ++checks;                                                              \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                      \
    } while (0)

// Counts copies; moves are free.
struct Counted {
    int v;
    static inline std::atomic<long> copies{0};
    explicit Counted(int x) : v(x) {}
    Counted(const Counted& o) : v(o.v) { ++copies; }
    Counted(Counted&&) noexcept = default;
    Counted& operator=(const Counted& o) {
        v = o.v;
        ++copies;
        return *this;
    }
    Counted& operator=(Counted&&) noexcept = default;
};

static ParOpts opts_with(int workers, ParChunking c = ParChunking::ShrinkingChunks,
                         ParOrder o = ParOrder::InputOrder) {
    ParOpts p{};
    p.workers = workers;
    p.chunking = c;
    p.order = o;
    return p;
}

// A pull over batches of the given sizes; elements count up from 0.
template <class A, class Make>
static auto pull_of(std::vector<int> sizes, Make make) {
    auto state = std::make_shared<std::pair<std::size_t, int>>(0, 0);
    return [sizes, state, make]() {
        std::vector<A> xs;
        if (state->first < sizes.size()) {
            const int n = sizes[state->first++];
            for (int k = 0; k < n; ++k) xs.push_back(make(state->second++));
        }
        return std::tuple<bool, std::string, std::vector<A>>(true, std::string(), std::move(xs));
    };
}

static const std::vector<int> kSizes = {5, 1, 17, 3, 40, 2, 64, 1};
static int total(const std::vector<int>& sizes) {
    int t = 0;
    for (int s : sizes) t += s;
    return t;
}

// The stream stages hand each unit result to the sink without copying it.
static void test_sink_moves() {
    for (int w : {1, 4}) {
        for (ParOrder o : {ParOrder::InputOrder, ParOrder::ArrivalOrder}) {
            const ParOpts opts = opts_with(w, ParChunking::FixedChunks, o);
            auto ints = [](int i) { return i; };

            long seen = 0;
            std::function<int(std::vector<Counted>)> sink = [&](std::vector<Counted> ys) {
                seen += static_cast<long>(ys.size());
                return 0;
            };

            Counted::copies = 0;
            auto f = [](const int& x) { return Counted(2 * x); };
            psmapNative(opts, f, pull_of<int>(kSizes, ints), sink);
            CHECK(seen == total(kSizes));
            CHECK(Counted::copies == 0);

            seen = 0;
            Counted::copies = 0;
            auto g = [](const int& x) {
                std::vector<Counted> v;
                v.emplace_back(x);
                v.emplace_back(x);
                return v;
            };
            psconcatMapNative(opts, g, pull_of<int>(kSizes, ints), sink);
            CHECK(seen == 2 * total(kSizes));
            CHECK(Counted::copies == 0);

            // psfilterNative copies each survivor once out of the shared
            // batch; the sink adds none.
            seen = 0;
            Counted::copies = 0;
            auto counted = [](int i) { return Counted(i); };
            auto even = [](const Counted& c) { return c.v % 2 == 0; };
            psfilterNative(opts, even, pull_of<Counted>(kSizes, counted), sink);
            const long survivors = (total(kSizes) + 1) / 2;
            CHECK(seen == survivors);
            CHECK(Counted::copies == survivors);
        }
    }
}

// `workers`, then MORLOC_THREADS, then the CPUs the process may use.
static void test_worker_count() {
    const char* saved = std::getenv("MORLOC_THREADS");
    const std::string keep = saved ? saved : "";
    ParOpts d = opts_with(0);
    d.workers.reset();

    unsetenv("MORLOC_THREADS");
    const std::size_t cpus = mlcpar::available_cpus();
    CHECK(cpus >= 1);
    CHECK(mlcpar::worker_count(d) == cpus);
    CHECK(mlcpar::worker_count(opts_with(0)) == cpus);
    CHECK(mlcpar::worker_count(opts_with(-3)) == cpus);
    CHECK(mlcpar::worker_count(opts_with(3)) == 3);

    setenv("MORLOC_THREADS", "5", 1);
    CHECK(mlcpar::worker_count(d) == 5);
    CHECK(mlcpar::worker_count(opts_with(0)) == 5);
    CHECK(mlcpar::worker_count(opts_with(3)) == 3);
    for (const char* v : {"4 ", " 4", "  4  "}) {
        setenv("MORLOC_THREADS", v, 1);
        CHECK(mlcpar::worker_count(d) == 4);
    }
    for (const char* v : {"0", "", " ", "+4", "-4", "4_0", "1e2", "4x", "\t4", "99999999999999999999"}) {
        setenv("MORLOC_THREADS", v, 1);
        CHECK(mlcpar::worker_count(d) == cpus);
    }

    // Run under `taskset -c 0-1` with MLCPAR_EXPECT_CPUS=2.
    if (const char* want = std::getenv("MLCPAR_EXPECT_CPUS")) {
        unsetenv("MORLOC_THREADS");
        CHECK(mlcpar::worker_count(d) == static_cast<std::size_t>(std::atoi(want)));
        std::printf("default worker count %zu, expected %s\n", mlcpar::worker_count(d), want);
    }

    if (saved) setenv("MORLOC_THREADS", keep.c_str(), 1);
    else unsetenv("MORLOC_THREADS");
}

// The two-argument forms compute the count themselves and agree with the
// forms that take it.
static void test_count_overloads() {
    for (ParChunking c : {ParChunking::EvenChunks, ParChunking::ShrinkingChunks, ParChunking::FixedChunks}) {
        ParOpts o = opts_with(0, c);
        o.chunkSize = 3;
        for (std::size_t n : {0, 1, 7, 100, 1000}) {
            CHECK(mlcpar::ranges(n, o) == mlcpar::ranges(n, o, mlcpar::worker_count(o)));
            for (std::size_t w : {1, 2, 7}) {
                std::vector<int> hits(n, 0);
                const auto spans = mlcpar::ranges(n, o, w);
                mlcpar::run_spans(w, spans.size(), [&](std::size_t i) {
                    for (std::size_t j = spans[i].first; j < spans[i].second; ++j) hits[j] += 1;
                });
                bool once = true;
                for (int h : hits) once = once && h == 1;
                CHECK(once);
            }
            std::vector<int> hits(n, 0);
            const auto spans = mlcpar::ranges(n, o);
            mlcpar::run_spans(o, spans.size(), [&](std::size_t i) {
                for (std::size_t j = spans[i].first; j < spans[i].second; ++j) hits[j] += 1;
            });
            bool once = true;
            for (int h : hits) once = once && h == 1;
            CHECK(once);
        }
    }
}

// Movable, neither copyable nor assignable.
struct MoveOnly {
    std::unique_ptr<int> p;
    explicit MoveOnly(int x) : p(std::make_unique<int>(x)) {}
    MoveOnly(MoveOnly&&) noexcept = default;
    MoveOnly(const MoveOnly&) = delete;
    MoveOnly& operator=(const MoveOnly&) = delete;
    MoveOnly& operator=(MoveOnly&&) = delete;
};

static std::vector<ParOpts> all_opts() {
    std::vector<ParOpts> out;
    for (int w : {1, 2, 7, 12}) {
        for (ParChunking c : {ParChunking::EvenChunks, ParChunking::ShrinkingChunks, ParChunking::FixedChunks}) {
            ParOpts o = opts_with(w, c);
            o.chunkSize = 3;
            out.push_back(o);
        }
    }
    return out;
}

static void test_pfilter_rvalue() {
    auto keep = [](int x) { return x % 3 != 1; };
    for (const ParOpts& o : all_opts()) {
        for (int n : {0, 1, 2, 10, 257, 1000}) {
            std::vector<int> ref;
            for (int i = 0; i < n; ++i) if (keep(i)) ref.push_back(i);

            std::vector<int> ints(n);
            for (int i = 0; i < n; ++i) ints[i] = i;
            CHECK(pfilterWith(o, keep, std::move(ints)) == ref);
            CHECK(ints.empty());

            // Order kept, no copies, for a type with no copy or assignment.
            std::vector<MoveOnly> ms;
            for (int i = 0; i < n; ++i) ms.emplace_back(i);
            auto got = pfilterWith(o, [&](const MoveOnly& m) { return keep(*m.p); }, std::move(ms));
            bool same = got.size() == ref.size();
            for (std::size_t j = 0; same && j < got.size(); ++j) same = *got[j].p == ref[j];
            CHECK(same);
            CHECK(ms.empty());

            // An rvalue moves survivors; an lvalue, const or not, copies them
            // and leaves the input as it was.
            std::vector<Counted> cs;
            for (int i = 0; i < n; ++i) cs.emplace_back(i);
            auto ckeep = [&](const Counted& c) { return keep(c.v); };
            Counted::copies = 0;
            auto from_lvalue = pfilterWith(o, ckeep, cs);
            CHECK(Counted::copies == static_cast<long>(ref.size()));
            CHECK(cs.size() == static_cast<std::size_t>(n));
            const std::vector<Counted>& ccs = cs;
            Counted::copies = 0;
            auto from_const = pfilterWith(o, ckeep, ccs);
            CHECK(Counted::copies == static_cast<long>(ref.size()));
            Counted::copies = 0;
            auto from_rvalue = pfilterWith(o, ckeep, std::move(cs));
            CHECK(Counted::copies == 0);
            CHECK(from_rvalue.size() == ref.size() && from_lvalue.size() == ref.size() &&
                  from_const.size() == ref.size());
            bool eq = true;
            for (std::size_t j = 0; eq && j < ref.size(); ++j)
                eq = from_rvalue[j].v == ref[j] && from_lvalue[j].v == ref[j] && from_const[j].v == ref[j];
            CHECK(eq);
        }
    }
}

// A failing predicate reaches the caller with its message, and the input is
// consumed.
static void test_pfilter_rvalue_throws() {
    for (const ParOpts& o : all_opts()) {
        std::vector<MoveOnly> ms;
        for (int i = 0; i < 500; ++i) ms.emplace_back(i);
        std::string what;
        try {
            pfilterWith(o, [](const MoveOnly& m) {
                if (*m.p == 321) throw std::runtime_error("boom-at-321");
                return true;
            }, std::move(ms));
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        CHECK(what == "boom-at-321");
        CHECK(ms.empty());
    }
}

static const std::vector<std::size_t> kFoldSizes = {0, 1, 2, 255, 256, 257, 511, 1000, 5000};

// Exact monoids: the block fold equals the serial fold under every option.
static void test_pfold_exact() {
    auto sum = [](std::vector<long> v) {
        long s = 0;
        for (long x : v) s += x;
        return s;
    };
    auto cat = [](std::vector<std::vector<int>> v) {
        std::vector<int> out;
        for (auto& p : v) out.insert(out.end(), p.begin(), p.end());
        return out;
    };
    auto str = [](std::vector<std::string> v) {
        std::string out;
        for (auto& p : v) out += p;
        return out;
    };
    using Counts = std::map<int, long>;
    auto merge = [](std::vector<Counts> v) {
        Counts out;
        for (auto& c : v)
            for (auto& [k, n] : c) out[k] += n;
        return out;
    };
    for (std::size_t n : kFoldSizes) {
        std::vector<int> xs(n);
        for (std::size_t i = 0; i < n; ++i) xs[i] = static_cast<int>(i * 7919 % 1009);
        long rsum = 0;
        std::vector<int> rcat;
        std::string rstr;
        Counts rcounts;
        for (int x : xs) {
            rsum += 3L * x - 1000;
            rcat.push_back(x);
            rcat.push_back(-x);
            rstr += std::to_string(x) + ",";
            rcounts[x % 13] += 1;
        }
        for (const ParOpts& o : all_opts()) {
            CHECK(pfoldMapBlocks(o, [](const int& x) { return 3L * x - 1000; }, sum, xs) == rsum);
            CHECK(pfoldMapBlocks(o, [](const int& x) { return std::vector<int>{x, -x}; }, cat, xs) == rcat);
            CHECK(pfoldMapBlocks(o, [](const int& x) { return std::to_string(x) + ","; }, str, xs) == rstr);
            CHECK(pfoldMapBlocks(o, [](const int& x) { return Counts{{x % 13, 1}}; }, merge, xs) == rcounts);
        }
    }
}

// Terms whose sum depends on the grouping: 1e16 + 1 is 1e16.
static double big_small(int i) { return i % 4 == 0 ? 1.0e16 : i % 4 == 2 ? -1.0e16 : 1.0; }

static double fold_sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

// The result depends on n only: the same under every worker count and
// schedule, and equal to folding the n-fixed blocks in order.
static void test_pfold_real() {
    auto mconcat = [](std::vector<double> v) { return fold_sum(v); };
    bool any_differs = false;
    for (std::size_t n : kFoldSizes) {
        std::vector<int> xs(n);
        for (std::size_t i = 0; i < n; ++i) xs[i] = static_cast<int>(i);
        const std::size_t bsize = n == 0 ? 1 : (n + 255) / 256;
        std::vector<double> blocks;
        for (std::size_t lo = 0; lo < n; lo += bsize) {
            std::vector<double> b;
            for (std::size_t j = lo; j < std::min(lo + bsize, n); ++j) b.push_back(big_small(xs[j]));
            blocks.push_back(fold_sum(b));
        }
        CHECK(blocks.size() <= 256);
        const double ref = fold_sum(blocks);
        std::vector<double> all;
        for (int x : xs) all.push_back(big_small(x));
        any_differs = any_differs || fold_sum(all) != ref;
        for (const ParOpts& o : all_opts()) {
            const double got = pfoldMapBlocks(o, [](const int& x) { return big_small(x); }, mconcat, xs);
            CHECK(got == ref);
        }
    }
    CHECK(any_differs);
}

// One mconcat per block plus one over the blocks, no copies of a monoid
// value, and a failure in `f` reaches the caller.
static void test_pfold_calls() {
    for (std::size_t n : kFoldSizes) {
        std::vector<int> xs(n, 1);
        for (const ParOpts& o : all_opts()) {
            std::atomic<long> calls{0};
            std::atomic<std::size_t> widest{0};
            auto mconcat = [&](std::vector<Counted> v) {
                ++calls;
                std::size_t k = v.size();
                for (std::size_t seen = widest.load(); k > seen && !widest.compare_exchange_weak(seen, k);) {}
                int s = 0;
                for (auto& c : v) s += c.v;
                return Counted(s);
            };
            Counted::copies = 0;
            const Counted got = pfoldMapBlocks(o, [](const int& x) { return Counted(x); }, mconcat, xs);
            CHECK(got.v == static_cast<int>(n));
            CHECK(Counted::copies == 0);
            const std::size_t bsize = n == 0 ? 1 : (n + 255) / 256;
            const std::size_t nblocks = (n + bsize - 1) / bsize;
            CHECK(calls == static_cast<long>(n == 0 ? 1 : nblocks + 1));
            CHECK(widest <= std::max<std::size_t>(nblocks, bsize));
        }
    }
    for (const ParOpts& o : all_opts()) {
        std::vector<int> xs(3000);
        for (int i = 0; i < 3000; ++i) xs[i] = i;
        std::string what;
        try {
            pfoldMapBlocks(o, [](const int& x) {
                if (x == 2345) throw std::runtime_error("boom-at-2345");
                return x;
            }, [](std::vector<int> v) { return static_cast<int>(v.size()); }, xs);
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        CHECK(what == "boom-at-2345");
    }
}

// Many small calls, nested calls and a typed failure from any span, on the
// runtime's helpers or (MORLOC_PAR_POOL=0) on threads started per call.
static void test_small_and_nested_calls() {
    for (int k = 0; k < 20000; ++k) {
        const int n = 2 + k % 7;
        std::vector<int> xs(n);
        for (int i = 0; i < n; ++i) xs[i] = i + k;
        auto ys = pmapWith(opts_with(0), [](const int& x) { return x * 2; }, xs);
        bool ok = static_cast<int>(ys.size()) == n;
        for (int i = 0; ok && i < n; ++i) ok = ys[i] == 2 * (i + k);
        CHECK(ok);
        if (!ok) break;
    }
    std::vector<int> outer(48);
    for (int i = 0; i < 48; ++i) outer[i] = i;
    auto sums = pmapWith(opts_with(4), [](const int& x) {
        std::vector<int> inner(x + 1);
        for (int i = 0; i <= x; ++i) inner[i] = i;
        auto sq = pmapWith(opts_with(3), [](const int& y) { return y * y; }, inner);
        long s = 0;
        for (int v : sq) s += v;
        return s;
    }, outer);
    bool ok = true;
    for (int x = 0; x < 48; ++x) ok = ok && sums[x] == static_cast<long>(x) * (x + 1) * (2 * x + 1) / 6;
    CHECK(ok);
    struct Mine : std::runtime_error { using std::runtime_error::runtime_error; };
    for (int at : {0, 17, 199}) {
        std::vector<int> xs(200);
        for (int i = 0; i < 200; ++i) xs[i] = i;
        std::string what;
        try {
            pmapWith(opts_with(6, ParChunking::FixedChunks), [at](const int& x) {
                if (x == at) throw Mine("mine-" + std::to_string(x));
                return x;
            }, xs);
        } catch (const Mine& e) {
            what = e.what();
        }
        CHECK(what == "mine-" + std::to_string(at));
    }
}

int main() {
    test_small_and_nested_calls();
    test_sink_moves();
    test_pfold_exact();
    test_pfold_real();
    test_pfold_calls();
    test_pfilter_rvalue();
    test_pfilter_rvalue_throws();
    test_worker_count();
    test_count_overloads();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
