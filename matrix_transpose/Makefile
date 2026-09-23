make:
	nvcc -Xptxas -v -Xptxas -O3 -O3 -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o transpose transpose.cu -lcublas

lineinfo:
	nvcc -Xptxas -O3 -O3 -lineinfo -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o transpose transpose.cu -lcublas

ptx:
	nvcc -ptx -Xptxas -O3 -O3 -arch=compute_86 -code=sm_86 -gencode arch=compute_86,code=sm_86 -std=c++20 -o transpose.ptx transpose.cu -lcublas

run:
	./transpose