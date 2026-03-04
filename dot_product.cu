#include <iostream>
#include <cstdlib>
#include <chrono>
#include <omp.h>
#include <cuda_runtime.h>

#define N 100000000

using namespace std;

__global__ void dotProductKernel(double *A, double *B, double *partial, int n)
{
    __shared__ double cache[256];

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;

    double temp = 0;

    while (tid < n)
    {
        temp += A[tid] * B[tid];
        tid += blockDim.x * gridDim.x;
    }

    cache[cacheIndex] = temp;
    __syncthreads();

    int i = blockDim.x / 2;

    while (i != 0)
    {
        if (cacheIndex < i)
            cache[cacheIndex] += cache[cacheIndex + i];

        __syncthreads();
        i /= 2;
    }

    if (cacheIndex == 0)
        partial[blockIdx.x] = cache[0];
}

double dotProductOMP(double *A, double *B, int n)
{
    double sum = 0;

    #pragma omp parallel for reduction(+:sum)
    for(int i=0;i<n;i++)
        sum += A[i]*B[i];

    return sum;
}

double dotProductCUDA(double *A, double *B, int n)
{
    double *d_A, *d_B, *d_partial;

    int threads = 256;
    int blocks = 256;

    double *partial = new double[blocks];

    cudaMalloc((void**)&d_A, n*sizeof(double));
    cudaMalloc((void**)&d_B, n*sizeof(double));
    cudaMalloc((void**)&d_partial, blocks*sizeof(double));

    cudaMemcpy(d_A, A, n*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, n*sizeof(double), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    dotProductKernel<<<blocks,threads>>>(d_A,d_B,d_partial,n);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds,start,stop);

    cout<<"Kernel Time (ms): "<<milliseconds<<endl;

    cudaMemcpy(partial,d_partial,blocks*sizeof(double),cudaMemcpyDeviceToHost);

    double sum = 0;

    for(int i=0;i<blocks;i++)
        sum += partial[i];

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_partial);

    delete[] partial;

    return sum;
}

int main()
{
    double *A = new double[N];
    double *B = new double[N];

    for(int i=0;i<N;i++)
    {
        A[i] = rand()/(double)RAND_MAX;
        B[i] = rand()/(double)RAND_MAX;
    }

    auto t0 = chrono::high_resolution_clock::now();

    double c = dotProductOMP(A,B,N);

    auto t1 = chrono::high_resolution_clock::now();

    double d = dotProductCUDA(A,B,N);

    auto t2 = chrono::high_resolution_clock::now();

    chrono::duration<double> ompTime = t1 - t0;
    chrono::duration<double> cudaTime = t2 - t1;

    cout<<"OMP Result: "<<c<<endl;
    cout<<"CUDA Result: "<<d<<endl;

    cout<<"OMP Time: "<<ompTime.count()<<" sec"<<endl;
    cout<<"CUDA Total Time: "<<cudaTime.count()<<" sec"<<endl;

    cout<<"GPU Speedup: "<<ompTime.count()/cudaTime.count()<<endl;

    delete[] A;
    delete[] B;

    return 0;
}