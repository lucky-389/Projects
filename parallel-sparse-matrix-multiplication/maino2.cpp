#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <cstring>
#include <climits>
#include <omp.h>
#include <unordered_map>
#include <mpi.h>
#include "main.h"
#include "cuda.cuh"
#include <chrono>

using namespace std;
typedef uint64_t ll;

// Temporary storage for a single block when reading input
struct BlockEntry {
    int blockStartRow;
    int blockStartCol;
    ll *blockValues;     // flattened blockSize x blockSize
};

// Load N sparse matrices from folderPath, compute local product into 'result'
bool loadSparseMatrices(const string &folderPath,
                         int &N,
                         int &blockSize,
                         int seg[][2],
                         SparseMatrix &result)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Read global sizes
    ifstream sizeFile(folderPath + "/size");
    if (!sizeFile.is_open()) return false;
    sizeFile >> N >> blockSize;
    sizeFile.close();

    // Compute segment for each rank
    int len = N / size;
    seg[0][0] = 0;
    seg[0][1] = (N - 1) / size;
    for (int i = 1; i < size; ++i) {
        seg[i][0] = seg[i-1][1] + 1;
        seg[i][1] = seg[i][0] + len - 1;
        if (i < N % size) seg[i][1]++;
    }
    if (rank < N % size) len++;

    // Allocate array of matrices for this rank
    SparseMatrix *matrices = new SparseMatrix[len];

    #pragma omp parallel for schedule(dynamic)
    for (int m = seg[rank][0]; m <= seg[rank][1]; ++m) {
        string fileName = folderPath + "/matrix" + to_string(m + 1);
        ifstream in(fileName);
        if (!in.is_open()) continue;

        int idxLocal = m - seg[rank][0];
        SparseMatrix &M = matrices[idxLocal];
        int nonZeroBlocks;
        in >> M.height >> M.width >> nonZeroBlocks;
        M.blockSize = blockSize;
        M.numBlockRows = (M.height + blockSize - 1) / blockSize;
        M.numBlockCols = (M.width  + blockSize - 1) / blockSize;

        // Read temporary blocks
        BlockEntry *tempBlocks = new BlockEntry[nonZeroBlocks];
        for (int b = 0; b < nonZeroBlocks; ++b) {
            in >> tempBlocks[b].blockStartRow >> tempBlocks[b].blockStartCol;
            int rowOffset = tempBlocks[b].blockStartRow;
            int colOffset = tempBlocks[b].blockStartCol;
            int rowCount  = min(blockSize, M.height - rowOffset);
            int colCount  = min(blockSize, M.width  - colOffset);

            // Allocate and zero-initialize the block
            tempBlocks[b].blockValues = new ll[blockSize * blockSize];
            memset(tempBlocks[b].blockValues, 0, sizeof(ll) * blockSize * blockSize);

            for (int i = 0; i < rowCount; ++i) {
                for (int j = 0; j < colCount; ++j) {
                    in >> tempBlocks[b].blockValues[i * blockSize + j];
                }
            }
        }
        in.close();

        // Count blocks per block-row
        int *rowCounts = new int[M.numBlockRows];
        memset(rowCounts, 0, sizeof(int) * M.numBlockRows);
        for (int b = 0; b < nonZeroBlocks; ++b) {
            int br = tempBlocks[b].blockStartRow / blockSize;
            rowCounts[br]++;
        }

        // Allocate per-row arrays
        BlockEntry **blocksByRow = new BlockEntry*[M.numBlockRows];
        for (int r = 0; r < M.numBlockRows; ++r) {
            blocksByRow[r] = new BlockEntry[rowCounts[r]];
        }

        // Distribute entries into rows
        int *offsets = new int[M.numBlockRows];
        memset(offsets, 0, sizeof(int) * M.numBlockRows);
        for (int b = 0; b < nonZeroBlocks; ++b) {
            int br = tempBlocks[b].blockStartRow / blockSize;
            int off = offsets[br]++;
            blocksByRow[br][off] = tempBlocks[b];  // moves pointer ownership
        }

        // Sort each row by block column
        for (int r = 0; r < M.numBlockRows; ++r) {
            sort(blocksByRow[r],
                 blocksByRow[r] + rowCounts[r],
                 [blockSize](const BlockEntry &A, const BlockEntry &B) {
                     return (A.blockStartCol / blockSize) < (B.blockStartCol / blockSize);
                 });
        }

        // Build CSR-like structure
        M.rowPointers = new int[M.numBlockRows + 1];
        M.rowPointers[0] = 0;
        for (int r = 0; r < M.numBlockRows; ++r) {
            M.rowPointers[r+1] = M.rowPointers[r] + rowCounts[r];
        }
        int totalBlocks = M.rowPointers[M.numBlockRows];

        M.colIndices = new int[totalBlocks];
        M.values     = new ll[totalBlocks * blockSize * blockSize];

        // Flatten blocks into BSR arrays
        for (int r = 0; r < M.numBlockRows; ++r) {
            int base = M.rowPointers[r];
            for (int j = 0; j < rowCounts[r]; ++j) {
                int blkIdx = base + j;
                BlockEntry &blk = blocksByRow[r][j];
                M.colIndices[blkIdx] = blk.blockStartCol / blockSize;
                memcpy(&M.values[(size_t)blkIdx * blockSize * blockSize],
                       blk.blockValues,
                       sizeof(ll) * blockSize * blockSize);
                delete[] blk.blockValues;
            }
            delete[] blocksByRow[r];
        }

        // Cleanup
        delete[] blocksByRow;
        delete[] rowCounts;
        delete[] offsets;
        delete[] tempBlocks;

        #pragma omp critical
        cout << "Loaded matrix " << (m+1) << " (" << M.height << "x" << M.width << "), blocks=" << totalBlocks << endl;
    }

    // Here you would call multiplySparseMatricesCUDA(matrices, len, result);
    // SparseMatrix *result;
    result = SparseMatrix();
    multiplySparseMatricesCUDA(matrices, len, result);

    // Cleanup local matrices (deep cleanup omitted for brevity)
    // delete[] matrices;

    return true;
}

// -----------------------------------------------------------------------------
// Helper routines: send / recv a single SparseMatrix
// -----------------------------------------------------------------------------
void sendSparseMatrix(const SparseMatrix &M, int dest, int tagBase, MPI_Comm comm) {
    int header[5] = { M.height, M.width, M.blockSize,
                      M.numBlockRows, M.numBlockCols };
    MPI_Send(header, 5, MPI_INT, dest, tagBase+0, comm);

    int nnzBlocks = M.rowPointers[M.numBlockRows];
    // send rowPointers
    MPI_Send(M.rowPointers,
             M.numBlockRows+1, MPI_INT,
             dest, tagBase+1, comm);
    // send colIndices
    MPI_Send(M.colIndices,
             nnzBlocks, MPI_INT,
             dest, tagBase+2, comm);
    // send values
    MPI_Send(M.values,
             nnzBlocks * M.blockSize * M.blockSize,
             MPI_UINT64_T,
             dest, tagBase+3, comm);
}

void recvSparseMatrix(SparseMatrix &M, int src, int tagBase, MPI_Comm comm) {
    int header[5];
    MPI_Recv(header, 5, MPI_INT, src, tagBase+0, comm, MPI_STATUS_IGNORE);
    M.height      = header[0];
    M.width       = header[1];
    M.blockSize   = header[2];
    M.numBlockRows= header[3];
    M.numBlockCols= header[4];

    int nnzBlocks; 
    // allocate and recv rowPointers
    M.rowPointers = new int[M.numBlockRows+1];
    MPI_Recv(M.rowPointers,
             M.numBlockRows+1, MPI_INT,
             src, tagBase+1, comm, MPI_STATUS_IGNORE);
    nnzBlocks = M.rowPointers[M.numBlockRows];

    // allocate and recv colIndices
    M.colIndices = new int[nnzBlocks];
    MPI_Recv(M.colIndices,
             nnzBlocks, MPI_INT,
             src, tagBase+2, comm, MPI_STATUS_IGNORE);

    // allocate and recv values
    size_t valsLen = (size_t)nnzBlocks * M.blockSize * M.blockSize;
    M.values = new ll[valsLen];
    MPI_Recv(M.values,
             valsLen, MPI_UINT64_T,
             src, tagBase+3, comm, MPI_STATUS_IGNORE);
}

void writeSparseMatrix(const SparseMatrix &M, const string &fileName) {
    ofstream out(fileName);
    if (!out.is_open()) {
        cerr << "Failed to open file: " << fileName << endl;
        return;
    }
    
    // int totalBlocks = M.rowPointers[M.numBlockRows];
    // check non-zero block count
    totalBlocks = 0;
    for (int r = 0; r < M.numBlockRows; ++r) {
        for (int idx = M.rowPointers[r] ; idx < M.rowPointers[r+1] ; idx++)
        {
            int rowStart = r * M.blockSize;
            int colStart = M.colIndices[idx] * M.blockSize;
            out << rowStart << " " << colStart << "\n";

            const ll *blk = &M.values[(size_t)idx * M.blockSize * M.blockSize];
            bool iszero = true;
            for (int i = 0; i < min(M.blockSize, M.height - rowStart); ++i) {
                for (int j = 0; j < min(M.blockSize, M.width - colStart); ++j)
                {
                    if (blk[i * M.blockSize + j] != 0)
                    {
                        iszero = false;
                        break;
                    }
                }
            }
            if (!iszero)
            {
                totalBlocks++;
            }
            else
            {
                M.colIndices[idx] = -1;
            }
        }
    }
    
    out << M.height << " " << M.width << "\n" << totalBlocks << "\n";

    for (int r = 0; r < M.numBlockRows; ++r) {
        for (int idx = M.rowPointers[r]; idx < M.rowPointers[r + 1]; ++idx) {
            if (M.colIndices[idx] == -1)
            {
                continue;
            }
            int rowStart = r * M.blockSize;
            int colStart = M.colIndices[idx] * M.blockSize;
            out << rowStart << " " << colStart << "\n";

            const ll *blk = &M.values[(size_t)idx * M.blockSize * M.blockSize];
            for (int i = 0; i < min(M.blockSize, M.height - rowStart); ++i) {
                for (int j = 0; j < min(M.blockSize, M.width - colStart); ++j)
                    out << blk[i * M.blockSize + j] << " ";
                out << "\n";
            }
        }
    }

    out.close();
}


int main(int argc, char** argv) {
    if (argc != 2) {
        cerr << "Usage: ./a4 <folder_path>\n";
        return 1;
    }

    // Start the timer
    auto start = chrono::high_resolution_clock::now();

    MPI_Init(&argc, &argv);

    int N, blockSize;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int seg[size][2];

    SparseMatrix result;
    if (!loadSparseMatrices(string(argv[1]), N, blockSize, seg, result)) {
        cerr << "Error reading matrices.\n";
        MPI_Finalize();
        return 1;
    }
    const int TAG_BASE = 1000;    // any base value to separate tags

    if (rank == 0) {
        // allocate array to hold all partial results
        SparseMatrix *allResults = new SparseMatrix[size];
        // store own result first
        allResults[0] = result;
        // receive from ranks 1..size-1
        for (int src = 1; src < size; ++src) {
            recvSparseMatrix(allResults[src],
                             src,
                             TAG_BASE + src*10,
                             MPI_COMM_WORLD);
        }

        // now allResults[0..size-1] are filled
        // you can call final CUDA multiply:
        SparseMatrix finalResult;
        multiplySparseMatricesCUDA(allResults, size, finalResult);

        // write it out
        cout<<"i am writing\n";
        writeSparseMatrix(finalResult, "matrix");
        cout<<"written\n";

        // cleanup host memory
        for (int i = 0; i < size; ++i) {
            delete[] allResults[i].rowPointers;
            delete[] allResults[i].colIndices;
            delete[] allResults[i].values;
        }
        delete[] allResults;
    }
    else {
        // other ranks just send
        sendSparseMatrix(result,
                         0,
                         TAG_BASE + rank*10,
                         MPI_COMM_WORLD);
    }

    MPI_Finalize();

    // Stop the timer
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "Execution time: " << duration.count() << " ms" << endl;
    return 0;
}

