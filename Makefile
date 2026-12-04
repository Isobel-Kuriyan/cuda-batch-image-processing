NVCC = nvcc
FLAGS = -O3 -std=c++17

.PHONY: build run clean

build:
	$(NVCC) $(FLAGS) image_processing.cu -o image_processing.exe

run: build
	./image_processing.exe -n 500 -w 256 -h 256 -t 256

clean:
	rm -f image_processing.exe
