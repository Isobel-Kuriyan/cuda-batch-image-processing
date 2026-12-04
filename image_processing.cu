#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                   \
  do {                                                     \
    cudaError_t err = (call);                              \
    if (err != cudaSuccess) {                             \
      std::cerr << cudaGetErrorString(err) << std::endl;  \
      std::exit(EXIT_FAILURE);                            \
    }                                                     \
  } while (0)

// RGB-to-grayscale CUDA kernel.
__global__ void Grayscale(const unsigned char* rgb,
                          unsigned char* gray, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n) {
    gray[i] = (77 * rgb[3 * i] +
               150 * rgb[3 * i + 1] +
               29 * rgb[3 * i + 2]) / 256;
  }
}

// Gaussian blur using a 3x3 convolution filter.
__global__ void GaussianBlur(const unsigned char* input,
                             unsigned char* output,
                             int width, int height, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n) return;

  int image_size = width * height;
  int base = (i / image_size) * image_size;
  int local = i % image_size;

  int x = local % width;
  int y = local / width;

  if (x == 0 || y == 0 ||
      x == width - 1 || y == height - 1) {
    output[i] = input[i];
    return;
  }

  int sum = 0;

  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      int weight = (dy == 0 ? 2 : 1) *
                   (dx == 0 ? 2 : 1);

      sum += weight *
          input[base + (y + dy) * width + x + dx];
    }
  }

  output[i] = sum / 16;
}

// Sobel edge detection CUDA kernel.
__global__ void Sobel(const unsigned char* input,
                      unsigned char* output,
                      int width, int height, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n) return;

  int image_size = width * height;
  int local = i % image_size;
  int x = local % width;
  int y = local / width;

  if (x == 0 || y == 0 ||
      x == width - 1 || y == height - 1) {
    output[i] = 0;
    return;
  }

  int gx =
      -input[i - width - 1] +
       input[i - width + 1] -
       2 * input[i - 1] +
       2 * input[i + 1] -
       input[i + width - 1] +
       input[i + width + 1];

  int gy =
      -input[i - width - 1] -
       2 * input[i - width] -
       input[i - width + 1] +
       input[i + width - 1] +
       2 * input[i + width] +
       input[i + width + 1];

  int magnitude = abs(gx) + abs(gy);
  output[i] = magnitude > 255 ? 255 : magnitude;
}

// Generate a reproducible synthetic RGB dataset.
void GenerateImages(std::vector<unsigned char>& rgb,
                    int count, int width, int height) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> noise(0, 30);

  for (int k = 0; k < count; ++k) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        int i = k * width * height + y * width + x;

        int cx = width / 2 + (k % 31 - 15) * width / 256;
        int cy = height / 2;
        int radius = std::min(width, height) / 4;

        bool inside =
            1LL * (x - cx) * (x - cx) +
            1LL * (y - cy) * (y - cy) <
            1LL * radius * radius;

        rgb[3 * i] =
            std::min(255, (inside ? 220 : 35) + noise(rng));

        rgb[3 * i + 1] =
            std::min(255, (inside ? 160 : 75) + noise(rng));

        rgb[3 * i + 2] =
            std::min(255, (inside ? 80 : 120) + noise(rng));
      }
    }
  }
}

// CPU reference implementation.
void CpuPipeline(
    const std::vector<unsigned char>& rgb,
    std::vector<unsigned char>& gray,
    std::vector<unsigned char>& blur,
    std::vector<unsigned char>& edges,
    int width, int height, int count) {

  int n = count * width * height;

  for (int i = 0; i < n; ++i) {
    gray[i] = (77 * rgb[3 * i] +
               150 * rgb[3 * i + 1] +
               29 * rgb[3 * i + 2]) / 256;
  }

  blur = gray;

  for (int k = 0; k < count; ++k) {
    int base = k * width * height;

    for (int y = 1; y < height - 1; ++y) {
      for (int x = 1; x < width - 1; ++x) {
        int i = base + y * width + x;
        int sum = 0;

        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            int weight = (dy == 0 ? 2 : 1) *
                         (dx == 0 ? 2 : 1);

            sum += weight * gray[i + dy * width + dx];
          }
        }

        blur[i] = sum / 16;
      }
    }
  }

  std::fill(edges.begin(), edges.end(), 0);

  for (int k = 0; k < count; ++k) {
    int base = k * width * height;

    for (int y = 1; y < height - 1; ++y) {
      for (int x = 1; x < width - 1; ++x) {
        int i = base + y * width + x;

        int gx =
            -blur[i - width - 1] +
             blur[i - width + 1] -
             2 * blur[i - 1] +
             2 * blur[i + 1] -
             blur[i + width - 1] +
             blur[i + width + 1];

        int gy =
            -blur[i - width - 1] -
             2 * blur[i - width] -
             blur[i - width + 1] +
             blur[i + width - 1] +
             2 * blur[i + width] +
             blur[i + width + 1];

        edges[i] =
            std::min(255, std::abs(gx) + std::abs(gy));
      }
    }
  }
}

// Save image in PPM or PGM format.
void SaveImage(const std::string& filename,
               const unsigned char* data,
               int width, int height,
               bool rgb = false) {
  std::ofstream file(filename, std::ios::binary);

  if (!file) {
    std::cerr << "Cannot create " << filename << "\n";
    std::exit(EXIT_FAILURE);
  }

  file << (rgb ? "P6\n" : "P5\n")
       << width << " " << height << "\n255\n";

  file.write(
      reinterpret_cast<const char*>(data),
      width * height * (rgb ? 3 : 1));
}

int main(int argc, char** argv) {
  int count = 500;
  int width = 256;
  int height = 256;
  int threads = 256;

  if ((argc - 1) % 2 != 0) {
    std::cerr << "Usage: -n count -w width -h height -t threads\n";
    return 1;
  }

  for (int i = 1; i + 1 < argc; i += 2) {
    std::string arg = argv[i];
    int value = std::atoi(argv[i + 1]);

    if (arg == "-n") count = value;
    else if (arg == "-w") width = value;
    else if (arg == "-h") height = value;
    else if (arg == "-t") threads = value;
    else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 1;
    }
  }

  if (count <= 0 || width < 3 || height < 3 ||
      width > 8192 || height > 8192 ||
      threads <= 0 || threads > 1024) {
    std::cerr << "Invalid configuration\n";
    return 1;
  }

  long long pixels = 1LL * count * width * height;

  if (pixels > 200000000) {
    std::cerr << "Dataset exceeds memory safety limit\n";
    return 1;
  }

  int n = static_cast<int>(pixels);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  CUDA_CHECK(cudaSetDevice(0));

  if (threads > prop.maxThreadsPerBlock) {
    std::cerr << "Too many threads per block\n";
    return 1;
  }

  std::cout << "CUDA BATCH IMAGE PROCESSING\n";
  std::cout << "GPU: " << prop.name << "\n";
  std::cout << "Images: " << count << "\n";
  std::cout << "Resolution: " << width
            << " x " << height << "\n";
  std::cout << "Total pixels: " << n << "\n";
  std::cout << "Threads per block: " << threads << "\n";

  std::vector<unsigned char> rgb(3ULL * n);
  std::vector<unsigned char> gray(n), blur(n), edges(n);
  std::vector<unsigned char> cpu_gray(n);
  std::vector<unsigned char> cpu_blur(n);
  std::vector<unsigned char> cpu_edges(n);

  GenerateImages(rgb, count, width, height);

  std::cout << "Running CPU reference pipeline...\n";

  auto cpu_start = std::chrono::steady_clock::now();

  CpuPipeline(rgb, cpu_gray, cpu_blur, cpu_edges,
              width, height, count);

  auto cpu_stop = std::chrono::steady_clock::now();

  double cpu_ms =
      std::chrono::duration<double, std::milli>(
          cpu_stop - cpu_start).count();

  unsigned char *d_rgb, *d_gray, *d_blur, *d_edges;

  CUDA_CHECK(cudaMalloc(&d_rgb, 3ULL * n));
  CUDA_CHECK(cudaMalloc(&d_gray, n));
  CUDA_CHECK(cudaMalloc(&d_blur, n));
  CUDA_CHECK(cudaMalloc(&d_edges, n));

  int blocks = (n + threads - 1) / threads;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  std::cout << "Running CUDA pipeline...\n";
  std::cout << "CUDA blocks: " << blocks << "\n";

  auto gpu_total_start = std::chrono::steady_clock::now();

  CUDA_CHECK(cudaMemcpy(
      d_rgb, rgb.data(), 3ULL * n,
      cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaEventRecord(start));

  Grayscale<<<blocks, threads>>>(d_rgb, d_gray, n);
  CUDA_CHECK(cudaGetLastError());

  GaussianBlur<<<blocks, threads>>>(
      d_gray, d_blur, width, height, n);
  CUDA_CHECK(cudaGetLastError());

  Sobel<<<blocks, threads>>>(
      d_blur, d_edges, width, height, n);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float gpu_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));

  CUDA_CHECK(cudaMemcpy(
      gray.data(), d_gray, n, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(
      blur.data(), d_blur, n, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(
      edges.data(), d_edges, n, cudaMemcpyDeviceToHost));

  auto gpu_total_stop = std::chrono::steady_clock::now();

  double gpu_total_ms =
      std::chrono::duration<double, std::milli>(
          gpu_total_stop - gpu_total_start).count();

  long long mismatches = 0;

  for (int i = 0; i < n; ++i) {
    if (gray[i] != cpu_gray[i]) ++mismatches;
    if (blur[i] != cpu_blur[i]) ++mismatches;
    if (edges[i] != cpu_edges[i]) ++mismatches;
  }

  std::cout << std::fixed << std::setprecision(4);

  std::cout << "CPU time (ms): " << cpu_ms << "\n";
  std::cout << "GPU kernel time (ms): " << gpu_ms << "\n";
  std::cout << "GPU transfer + compute time (ms): "
            << gpu_total_ms << "\n";

  if (gpu_ms > 0) {
    std::cout << "Kernel speedup: "
              << cpu_ms / gpu_ms << "x\n";
  }

  if (gpu_total_ms > 0) {
    std::cout << "Transfer-inclusive speedup: "
              << cpu_ms / gpu_total_ms << "x\n";
  }

  std::cout << "Mismatched values: " << mismatches << "\n";

  std::cout << "Verification: "
            << (mismatches == 0 ? "PASSED" : "FAILED")
            << "\n";

  std::system("mkdir -p output");

  int image_size = width * height;

  for (int k = 0; k < std::min(count, 10); ++k) {
    int offset = k * image_size;
    std::string id = std::to_string(k);

    SaveImage("output/input_" + id + ".ppm",
              rgb.data() + 3 * offset,
              width, height, true);

    SaveImage("output/gray_" + id + ".pgm",
              gray.data() + offset, width, height);

    SaveImage("output/blur_" + id + ".pgm",
              blur.data() + offset, width, height);

    SaveImage("output/edges_" + id + ".pgm",
              edges.data() + offset, width, height);
  }

  std::ofstream metrics("output/metrics.csv");

  metrics << "images,width,height,pixels,cpu_ms,"
             "gpu_kernel_ms,gpu_total_ms,mismatches\n";

  metrics << count << "," << width << "," << height
          << "," << n << "," << cpu_ms
          << "," << gpu_ms << "," << gpu_total_ms
          << "," << mismatches << "\n";

  metrics.close();

  CUDA_CHECK(cudaFree(d_rgb));
  CUDA_CHECK(cudaFree(d_gray));
  CUDA_CHECK(cudaFree(d_blur));
  CUDA_CHECK(cudaFree(d_edges));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  if (mismatches == 0) {
    std::cout << "Processed " << count
              << " images successfully.\n";
  }

  return mismatches == 0 ? 0 : 1;
}
