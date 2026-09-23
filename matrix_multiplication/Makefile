make:
	nvcc -Xptxas -O3 -O3 -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o matmul matmul.cu -lcurand -lcublas

lineinfo:
	nvcc -Xptxas -O3 -O3 -lineinfo -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o matmul matmul.cu -lcurand -lcublas


ptx:
	nvcc -ptx -Xptxas -O3 -O3 -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o matmul.ptx matmul.cu -lcurand -lcublas

run:
	./matmul