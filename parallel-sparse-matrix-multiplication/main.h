#ifndef SPARSE_MATRIX_H
#define SPARSE_MATRIX_H

#include <vector>
#include <climits>
#include <unordered_map>

struct SparseMatrix {
    int height;
    int width;
    int blockSize;
    int numBlockRows;
    int numBlockCols;
    int *rowPointers;
    int *colIndices;
    uint64_t  *values;
};

#endif
