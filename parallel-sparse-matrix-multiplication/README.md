# Parallel sparse matrix multiplication

Build with `make a4` using MPI, OpenMP, a C++17 compiler and CUDA. Set `CUDA_HOME` and adjust the Makefile's `-arch=sm_35` flag for your GPU and toolkit.

Run `mpirun -np 1 ./a4 /path/to/input`. The input directory must contain the `size` file and matrix files read by `loadSparseMatrices` in [main.cpp](main.cpp). The original benchmark datasets and checker are not included, so the Makefile's benchmark and check targets require additional files.
