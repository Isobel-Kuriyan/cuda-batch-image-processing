# CUDA-Accelerated Batch Image Processing

## Overview

A GPU-accelerated image processing pipeline implemented
using custom CUDA kernels and C++17.

The default dataset contains 500 reproducibly generated
RGB images of resolution 256 x 256, representing
32,768,000 pixels.

## Algorithms

1. Weighted RGB-to-grayscale conversion
2. Gaussian blur using a 3x3 convolution filter
3. Sobel edge detection using horizontal and vertical gradients

Each CUDA thread processes one pixel. All images are processed
within a single batch execution.

Image boundaries are handled explicitly to prevent invalid
memory accesses and mixing pixels from adjacent images.

## Requirements

- NVIDIA CUDA-compatible GPU
- NVIDIA CUDA Toolkit
- nvcc compiler
- GNU Make
- Bash
- Python 3 and Pillow for optional visualization

## Build

    make build

## Run

    ./run.sh

## Custom configuration

    ./image_processing.exe -n 500 -w 256 -h 256 -t 256

Command-line arguments:

- -n: Number of images
- -w: Image width
- -h: Image height
- -t: CUDA threads per block

Alternatively:

    ./run.sh 500 256 256 256

## Visualization

    python3 -m pip install Pillow
    python3 visualize.py

## Output artifacts

The output directory contains:

- execution_log.txt
- metrics.csv
- Sample original RGB images
- Sample grayscale images
- Sample Gaussian-blurred images
- Sample Sobel edge maps
- PNG comparison images

Ten representative images are saved at each processing stage,
while the entire dataset is processed by the GPU.

## Correctness verification

A CPU reference implementation performs the same operations
using identical integer arithmetic.

Every grayscale, blurred and edge-detection value is compared
against its corresponding GPU result.

A successful execution reports zero mismatches.

## Performance evaluation

CUDA events measure GPU kernel execution time.

Host-side timers measure CPU computation and GPU execution
including host-device transfers, but excluding allocation.

Both kernel-only and transfer-inclusive speedups are reported
to distinguish computation from communication overhead.

## Dataset

The dataset consists of synthetic RGB images generated
with a fixed random seed. Images contain geometric shapes
and random noise.

No external datasets or copyrighted images are required.

## Technical considerations

- Parallel pixel-level computation
- CUDA memory allocation and transfers
- Separate input and output buffers
- Boundary handling for convolution
- CPU-GPU numerical verification
- CUDA event-based performance measurement
- Reproducible dataset generation

## Limitations

The GPU implementation uses global memory rather than
shared-memory tiling for convolution.

Synthetic images provide reproducible inputs but do not
represent the full complexity of real-world photographs.

Future improvements include shared-memory optimization,
asynchronous batch transfers and support for external images.

## Results

See output/execution_log.txt and output/metrics.csv
after executing the project on an NVIDIA GPU.
