.PHONY: all clean bench unit

all: unit
	morloc make -o test test.loc
	./test

clean:
	rm -rf test test-build pools/ bench bench-cross *-build* *.dat *.log unit/test_parallel

bench:
	bash ../parallel/bench/run.sh cpp

MLC_HOME = $${MORLOC_HOME:-/opt/morloc}

unit:
	$${CXX:-g++} -std=c++20 -pthread -Wall -Wextra -O1 -g -fsanitize=address,undefined \
		-include morloc_pch.hpp -I"$(MLC_HOME)/include" \
		-o unit/test_parallel unit/test_parallel.cpp \
		-L"$(MLC_HOME)/lib" -lcppmorloc -lmorloc -Wl,-rpath,"$(MLC_HOME)/lib"
	./unit/test_parallel
	MORLOC_PAR_POOL=0 ./unit/test_parallel
	if command -v taskset > /dev/null; then MLCPAR_EXPECT_CPUS=2 taskset -c 0-1 ./unit/test_parallel; fi
