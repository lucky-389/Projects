#include <cuda_runtime.h>
#include <iostream>
#include <cstring>
#include "main.h"

typedef uint64_t ll;

__global__ void bsrMultiplyKernel( int numBR, int numBC, int bs,
    const int* A_rowPtr, const int* A_colIdx, const ll* A_vals,
    const int* B_rowPtr, const int* B_colIdx, const ll* B_vals, ll* C_vals)
{
    int r = blockIdx.x;
    int c = blockIdx.y;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int blockArea = bs * bs;
    size_t outBase = size_t(r * numBC + c) * blockArea;

    for (int idx = tid; idx < blockArea; idx += nthreads)
    {
        ll sum = 0;
        int i0 = idx / bs;
        int j0 = idx % bs;

        int aStart = A_rowPtr[r], aEnd = A_rowPtr[r+1];
        for (int ai = aStart; ai < aEnd; ai++)
        {
            int k = A_colIdx[ai];
            const ll* Ablock = &A_vals[size_t(ai) * blockArea];

            int bStart = B_rowPtr[k], bEnd = B_rowPtr[k+1];
            for (int bi = bStart; bi < bEnd; bi++)
            {
                if (B_colIdx[bi] != c) continue;
                const ll* Bblock = &B_vals[size_t(bi) * blockArea];

                for (int t = 0; t < bs; t++)
                {
                    sum += Ablock[i0*bs + t] * Bblock[t*bs + j0];
                }
            }
        }

        C_vals[outBase + idx] = sum;
    }
}


void multiplySparseMatricesCUDA(const SparseMatrix* h_mats, int count, SparseMatrix& h_result)
{
    SparseMatrix temp = h_mats[0];
    for (int m = 1; m < count; m++)
    {
        const SparseMatrix& A = temp;
        const SparseMatrix& B = h_mats[m];
        int numBR = A.numBlockRows;
        int numBC = B.numBlockCols;
        int bs    = A.blockSize;
        int blockArea = bs * bs;

        int *dA_rowPtr, *dA_colIdx;
        ll  *dA_vals;
        int nnzA = A.rowPointers[numBR];
        cudaMalloc(&dA_rowPtr, sizeof(int)*(numBR+1));
        cudaMalloc(&dA_colIdx, sizeof(int)*nnzA);
        cudaMalloc(&dA_vals,    sizeof(ll)*nnzA*blockArea);
        cudaMemcpy(dA_rowPtr, A.rowPointers, sizeof(int)*(numBR+1), cudaMemcpyHostToDevice);
        cudaMemcpy(dA_colIdx,  A.colIndices, sizeof(int)*nnzA, cudaMemcpyHostToDevice);
        cudaMemcpy(dA_vals,    A.values,     sizeof(ll)*nnzA*blockArea, cudaMemcpyHostToDevice);

        int *dB_rowPtr, *dB_colIdx;
        ll  *dB_vals;
        int nnzB = B.rowPointers[B.numBlockRows];
        cudaMalloc(&dB_rowPtr, sizeof(int)*(B.numBlockRows+1));
        cudaMalloc(&dB_colIdx, sizeof(int)*nnzB);
        cudaMalloc(&dB_vals,    sizeof(ll)*nnzB*blockArea);
        cudaMemcpy(dB_rowPtr, B.rowPointers, sizeof(int)*(B.numBlockRows+1), cudaMemcpyHostToDevice);
        cudaMemcpy(dB_colIdx,  B.colIndices,  sizeof(int)*nnzB, cudaMemcpyHostToDevice);
        cudaMemcpy(dB_vals,    B.values,      sizeof(ll)*nnzB*blockArea, cudaMemcpyHostToDevice);

        ll *dC_vals;
        size_t Cgrid = (size_t)numBR * numBC * blockArea;
        cudaMalloc(&dC_vals, sizeof(ll)*Cgrid);

        int threads = min(1024, blockArea);
        dim3 grid(numBR, numBC);
        bsrMultiplyKernel<<<grid, threads, sizeof(ll)*blockArea>>>(numBR, numBC, bs, dA_rowPtr, dA_colIdx, dA_vals, dB_rowPtr, dB_colIdx, dB_vals, dC_vals);
        cudaDeviceSynchronize();

        ll *hC_vals = new ll[Cgrid];
        cudaMemcpy(hC_vals, dC_vals, sizeof(ll)*Cgrid, cudaMemcpyDeviceToHost);

        int *rowCounts = new int[numBR];
        memset(rowCounts, 0, sizeof(int)*numBR);
        for (int r = 0; r < numBR; r++)
        {
            for (int c = 0; c < numBC; c++)
            {
                ll *blk = &hC_vals[((size_t)r * numBC + c)*blockArea];
                for (int i = 0; i < blockArea; i++)
                {
                    if (blk[i] != 0)
                    {
                        rowCounts[r]++;
                        break;
                    }
                }
            }
        }
        int *rowPtr = new int[numBR+1];
        rowPtr[0] = 0;
        for (int r = 0; r < numBR; r++)
        {
            rowPtr[r+1] = rowPtr[r] + rowCounts[r];
        }
        int nnzC = rowPtr[numBR];
        int *colIdx = new int[nnzC];
        ll  *valsOut = new ll[nnzC*blockArea];
        int *offsets = new int[numBR];
        memcpy(offsets, rowPtr, sizeof(int)*numBR);
        for (int r = 0; r < numBR; r++)
        {
            for (int c = 0; c < numBC; c++)
            {
                ll *blk = &hC_vals[((size_t)r * numBC + c)*blockArea];
                bool nz = false;
                for (int i = 0; i < blockArea; i++)
                {
                    if (blk[i] != 0)
                    {
                        nz = true;
                        break;
                    }
                }
                if (!nz) continue;
                int outIdx = offsets[r]++;
                colIdx[outIdx] = c;
                memcpy(&valsOut[(size_t)outIdx*blockArea], blk, sizeof(ll)*blockArea);
            }
        }

        if (m > 1)
        {
            delete[] temp.rowPointers;
            delete[] temp.colIndices;
            delete[] temp.values;
        }
        delete[] hC_vals;
        delete[] rowCounts;
        delete[] offsets;

        temp.height = A.height;
        temp.width  = B.width;
        temp.blockSize    = bs;
        temp.numBlockRows = numBR;
        temp.numBlockCols = numBC;
        temp.rowPointers  = rowPtr;
        temp.colIndices   = colIdx;
        temp.values       = valsOut;

        cudaFree(dA_rowPtr); cudaFree(dA_colIdx); cudaFree(dA_vals);
        cudaFree(dB_rowPtr); cudaFree(dB_colIdx); cudaFree(dB_vals);
        cudaFree(dC_vals);
    }

    h_result = temp;
}

