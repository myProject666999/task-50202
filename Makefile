# Makefile for stable-scan: deterministic stable cumulative sums.
#
# Targets:
#   make            build static+shared library, CLI and C++ unit tests
#   make test       build and run C++ selftest + Python differential oracle
#   make bench      build and run all performance / SLO benchmarks
#   make asan       build with AddressSanitizer+UBSan and run the C++ tests
#   make clean      remove build artifacts

CXX      ?= g++
PYTHON   ?= python3
CXXSTD   := -std=c++17
WARN     := -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable \
            -Wno-missing-field-initializers
OPT      := -O3
PTHREAD  := -pthread

INC      := -Iinclude
BUILD    := build
SRC      := src
TESTS    := tests
CLI      := cli

CORE_SRCS   := $(SRC)/stable_scan.cpp $(SRC)/kernels.cpp
AVX512_SRC  := $(SRC)/kernels_avx512.cpp
CORE_OBJS   := $(BUILD)/stable_scan.o $(BUILD)/kernels.o
AVX512_OBJ  := $(BUILD)/kernels_avx512.o
LIB_OBJS    := $(CORE_OBJS) $(AVX512_OBJ)

CXXFLAGS_COMMON := $(CXXSTD) $(OPT) $(WARN) $(PTHREAD) $(INC) -fPIC
# The AVX-512 translation unit is built with its ISA flags; the other TUs use
# per-function target attributes + runtime dispatch, so the binary stays
# portable to x86-64 machines without AVX2/AVX-512.
AVX512_FLAGS := -mavx512f -mavx512dq -mavx512vl

LIB_A  := libstable_scan.a
LIB_SO := libstable_scan.so
CLI_BIN := stable_scan
TEST_BIN := test_stable_scan

.PHONY: all test bench asan clean force

all: $(LIB_A) $(LIB_SO) $(CLI_BIN) $(TEST_BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: $(SRC)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS_COMMON) -c $< -o $@

$(AVX512_OBJ): $(AVX512_SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS_COMMON) $(AVX512_FLAGS) -c $< -o $@

$(LIB_A): $(LIB_OBJS)
	ar rcs $@ $^

$(LIB_SO): $(LIB_OBJS)
	$(CXX) -shared -fPIC $(CXXSTD) -O3 $(PTHREAD) -o $@ $^

$(CLI_BIN): $(CLI)/scan_cli.cpp $(LIB_A)
	$(CXX) $(CXXFLAGS_COMMON) $< $(LIB_A) -o $@

$(TEST_BIN): $(TESTS)/test_stable_scan.cpp $(LIB_A)
	$(CXX) $(CXXFLAGS_COMMON) -g $< $(LIB_A) -o $@

test: all
	./$(TEST_BIN)
	$(PYTHON) -I $(TESTS)/oracle_test.py

bench: all
	./$(CLI_BIN) bench

# AddressSanitizer / UBSan build of the C++ test and a dedicated CLI run.
asan:
	$(CXX) $(CXXSTD) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    $(WARN) $(PTHREAD) $(INC) \
	    $(SRC)/stable_scan.cpp $(SRC)/kernels.cpp $(AVX512_SRC) \
	    $(TESTS)/test_stable_scan.cpp -o $(BUILD)/test_asan
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 ./$(BUILD)/test_asan
	$(CXX) $(CXXSTD) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    $(WARN) $(PTHREAD) $(INC) \
	    $(SRC)/stable_scan.cpp $(SRC)/kernels.cpp $(AVX512_SRC) \
	    $(CLI)/scan_cli.cpp -o $(BUILD)/scan_cli_asan
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 ./$(BUILD)/scan_cli_asan selftest

# ThreadSanitizer build for the shared pool / concurrent-call paths.
tsan:
	$(CXX) $(CXXSTD) -O1 -g -fsanitize=thread -fno-omit-frame-pointer \
	    $(WARN) $(PTHREAD) $(INC) \
	    $(SRC)/stable_scan.cpp $(SRC)/kernels.cpp $(AVX512_SRC) \
	    $(TESTS)/test_stable_scan.cpp -o $(BUILD)/test_tsan
	TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 ./$(BUILD)/test_tsan

clean:
	rm -rf $(BUILD) $(LIB_A) $(LIB_SO) $(CLI_BIN) $(TEST_BIN) \
	       bench-results.txt __pycache__ python/__pycache__
