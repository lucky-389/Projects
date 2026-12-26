#include <cuda_runtime.h>
#include <iostream>
#include <cstring>
#include "main.h"

void multiplySparseMatricesCUDA(const SparseMatrix* h_mats, int count, SparseMatrix& h_result);
