#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <climits>
#include <omp.h>
#include <unordered_map>

using namespace std;
typedef uint64_t ll;

// Represents a block-sparse matrix in BSR format
struct SparseMatrix {
    int height;
    int width;
    int blockSize;
    int numBlockRows;
    int numBlockCols;
    vector<int> rowPointers;      // size = numBlockRows + 1
    vector<int> colIndices;       // size = total non-zero blocks
    vector<ll> values;            // flattened blocks: totalBlocks * blockSize * blockSize
};

// Temporary storage for a single block when reading input
struct BlockEntry {
    int blockStartRow;
    int blockStartCol;
    vector<ll> blockValues;
};

// Load N sparse matrices from folderPath; returns false on error
bool loadSparseMatrices(const string &folderPath, int &N, int &blockSize, SparseMatrix *&matrices) {
    ifstream sizeFile(folderPath + "/size");
    if (!sizeFile.is_open()) return false;
    sizeFile >> N >> blockSize;
    sizeFile.close();

    matrices = new SparseMatrix[N];

    #pragma omp parallel for schedule(dynamic)
    for (int m = 0; m < N; ++m) {
        string fileName = folderPath + "/matrix" + to_string(m + 1);
        ifstream in(fileName);
        if (!in.is_open()) continue;

        SparseMatrix &M = matrices[m];
        int nonZeroBlocks;
        in >> M.height >> M.width >> nonZeroBlocks;
        M.blockSize = blockSize;
        M.numBlockRows = (M.height + blockSize - 1) / blockSize;
        M.numBlockCols = (M.width  + blockSize - 1) / blockSize;

        // Read temp blocks
        vector<BlockEntry> tempBlocks(nonZeroBlocks);
        for (int b = 0; b < nonZeroBlocks; ++b) {
            in >> tempBlocks[b].blockStartRow >> tempBlocks[b].blockStartCol;
            int rowOffset = tempBlocks[b].blockStartRow;
            int colOffset = tempBlocks[b].blockStartCol;
            int rowCount  = min(blockSize, M.height - rowOffset);
            int colCount  = min(blockSize, M.width  - colOffset);

            tempBlocks[b].blockValues.assign((size_t)blockSize * blockSize, 0LL);
            for (int i = 0; i < rowCount; ++i)
                for (int j = 0; j < colCount; ++j)
                    in >> tempBlocks[b].blockValues[i * blockSize + j];
        }
        in.close();

        // Organize by block-row and sort by block-col
        vector<vector<BlockEntry>> blocksByRow(M.numBlockRows);
        for (auto &blk : tempBlocks) {
            int br = blk.blockStartRow / blockSize;
            blocksByRow[br].push_back(move(blk));
        }
        for (auto &rowBlocks : blocksByRow) {
            sort(rowBlocks.begin(), rowBlocks.end(), [blockSize](auto &A, auto &B) {
                return (A.blockStartCol / blockSize) < (B.blockStartCol / blockSize);
            });
        }

        // Build BSR structure
        M.rowPointers.assign(M.numBlockRows + 1, 0);
        for (int r = 0; r < M.numBlockRows; ++r)
            M.rowPointers[r+1] = M.rowPointers[r] + blocksByRow[r].size();

        int totalBlocks = M.rowPointers.back();
        M.colIndices.resize(totalBlocks);
        M.values.resize((size_t)totalBlocks * blockSize * blockSize);

        for (int r = 0; r < M.numBlockRows; ++r) {
            int base = M.rowPointers[r];
            for (int j = 0; j < (int)blocksByRow[r].size(); ++j) {
                const auto &blk = blocksByRow[r][j];
                int idx = base + j;
                M.colIndices[idx] = blk.blockStartCol / blockSize;
                memcpy(&M.values[(size_t)idx * blockSize * blockSize],
                       blk.blockValues.data(), sizeof(ll) * blockSize * blockSize);
            }
        }

        #pragma omp critical
        cout << "Loaded matrix " << (m+1)
             << " (" << M.height << "x" << M.width << "), blocks="
             << totalBlocks << endl;
    }
    return true;
}

// Multiply two block-sparse matrices A and B, store result in C
void multiplyBlockSparseMatrices(const SparseMatrix &A,
                                 const SparseMatrix &B,
                                 SparseMatrix &C) {
    int bs = A.blockSize;
    C.height = A.height;
    C.width  = B.width;
    C.blockSize  = bs;
    C.numBlockRows = A.numBlockRows;
    C.numBlockCols = B.numBlockCols;

    // Prepare row pointers
    C.rowPointers.assign(C.numBlockRows + 1, 0);
    vector<unordered_map<int, vector<ll>>> rowAccumulators(C.numBlockRows);

    // For each block-row in A
    for (int r = 0; r < A.numBlockRows; ++r) {
        auto &accMap = rowAccumulators[r];
        int aBegin = A.rowPointers[r];
        int aEnd   = A.rowPointers[r+1];

        for (int ai = aBegin; ai < aEnd; ++ai) {
            int aBlocCol = A.colIndices[ai];
            const ll *Ablock = &A.values[(size_t)ai * bs * bs];
            int bBegin = B.rowPointers[aBlocCol];
            int bEnd   = B.rowPointers[aBlocCol+1];

            for (int bi = bBegin; bi < bEnd; ++bi) {
                int bBlocCol = B.colIndices[bi];
                const ll *Bblock = &B.values[(size_t)bi * bs * bs];

                auto &Cblock = accMap[bBlocCol];
                if (Cblock.empty())
                    Cblock.assign((size_t)bs * bs, 0LL);

                // Multiply two bs×bs blocks
                for (int i = 0; i < bs; ++i)
                    for (int j = 0; j < bs; ++j) {
                        ll sum = 0;
                        for (int t = 0; t < bs; ++t)
                            sum += Ablock[i*bs + t] * Bblock[t*bs + j];
                        Cblock[i*bs + j] += sum;
                    }
            }
        }
        C.rowPointers[r+1] = C.rowPointers[r] + accMap.size();
    }

    // Flatten accumulators into C.colIndices and C.values
    int totalBlocks = C.rowPointers.back();
    C.colIndices.resize(totalBlocks);
    C.values.resize((size_t)totalBlocks * bs * bs);

    for (int r = 0; r < C.numBlockRows; ++r) {
        int base = C.rowPointers[r];
        vector<int> cols;
        cols.reserve(rowAccumulators[r].size());
        for (auto &p : rowAccumulators[r]) cols.push_back(p.first);
        sort(cols.begin(), cols.end());
        for (int i = 0; i < (int)cols.size(); ++i) {
            int colIndex = cols[i];
            int idx      = base + i;
            C.colIndices[idx] = colIndex;
            memcpy(&C.values[(size_t)idx * bs * bs],
                   rowAccumulators[r][colIndex].data(),
                   sizeof(ll) * bs * bs);
        }
    }
}

// Write a sparse matrix in BSR format to file
void writeSparseMatrix(const SparseMatrix &M, const string &fileName) {
    ofstream out(fileName);
    out << M.height << " " << M.width << "\n"
        << (M.rowPointers.back()) << "\n";
    for (int r = 0; r < M.numBlockRows; ++r) {
        for (int idx = M.rowPointers[r]; idx < M.rowPointers[r+1]; ++idx) {
            int rowStart = r * M.blockSize;
            int colStart = M.colIndices[idx] * M.blockSize;
            out << rowStart << " " << colStart << "\n";
            const ll *blk = &M.values[(size_t)idx * M.blockSize * M.blockSize];
            for (int i = 0; i < M.blockSize; ++i) {
                for (int j = 0; j < M.blockSize; ++j)
                    out << blk[i * M.blockSize + j] << " ";
                out << "\n";
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        cerr << "Usage: ./a4 <folder_path>\n";
        return 1;
    }

    string folderPath = argv[1];
    SparseMatrix *matrices = nullptr;
    int N, blockSize;
    
    if (!loadSparseMatrices(folderPath, N, blockSize, matrices)) {
        cerr << "Error reading matrices.\n";
        return 1;
    }

    SparseMatrix result = matrices[0];
    for (int i = 1; i < N; ++i) {
        SparseMatrix temp;
        multiplyBlockSparseMatrices(result, matrices[i], temp);
        result = move(temp);
    }

    writeSparseMatrix(result, "matrix");
    delete[] matrices;
    return 0;
}
