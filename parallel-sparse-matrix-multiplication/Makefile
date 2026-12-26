## Compilers
CXX = mpicxx
NVCC = nvcc
CYY = g++

## Flags
CFLAGS = -O3 -fopenmp -march=native -std=c++17
CFLAGS_ = -O3 -march=native -std=c++17
CUDAFLAGS = -arch=sm_35 -Xcompiler=-fopenmp
LDFLAGS = -lcudart -L${CUDA_HOME}/lib64 -fopenmp

## Targets
a4: main.o cuda.o
	$(CXX) $^ -o $@ $(LDFLAGS)

main.o: main.cpp
	$(CXX) $(CFLAGS) -c $<

cuda.o: cuda.cu
	$(NVCC) $(CUDAFLAGS) -c $< -o $@

run_med: a4
	mpirun -np 1 a4 A4_TestCases/medium_test

run_large: a4
	mpirun -np 1 a4 A4_TestCases/large_test

check_med: run_med
	$(CYY) -std=c++17 ch.cpp -o ch

check_large: run_large
	$(CYY) -std=c++17 ch.cpp -o ch

med: check_med
	./ch medium

large: check_large
	./ch large

clean:
	rm -f *.o a4

.PHONY: clean