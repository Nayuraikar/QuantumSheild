# Architecture

## Layers

- `include/`: shared scalar types, standard parameters, and public CPU interfaces.
- `src/`: portable C11 reference components, organized by mathematical and algorithmic concern.
- `cuda/`: separate CUDA C++ kernels and runtime utilities. CUDA is discovered conditionally by CMake.
- `scheduler/`: planned host-side execution policy and AWACS selector.
- `tests/`: correctness tests, separate from performance programs.
- `benchmarks/` and `experiments/`: automation, configurations, notebooks, and measured outputs.
- `docs/`: algorithm, research, and experimental decisions.

The CPU implementation is intended to be the correctness reference. CPU and CUDA interfaces should use explicit-width integer types and identical mathematical conventions. The scalar math API accepts signed 64-bit operands and returns canonical residues in `[0, 3329)`. Polynomial outputs are canonical coefficient arrays in the ring `Z_3329[X]/(X^256 + 1)`. CUDA source is an initial kernel foundation and has not been validated unless built and run on CUDA hardware.

## Planned execution path

The eventual pipeline comprises FIPS 203 sampling and symmetric primitives, polynomial operations, NTT-domain operations, encoding/compression, and the three standardized KEM operations. Those components are not present yet. A trusted implementation may be used as an independent verifier and baseline, never as a replacement for the project's computational kernels.

AWACS is a proposed rule-based and measurable configuration selector. Candidate inputs include polynomial count, batch size, transform stage, block shape, shared-memory needs, and device resources. Candidate decisions include coefficient mapping, kernel variant, block configuration, and memory strategy. The first comparison should be against fixed configurations and a documented baseline; usefulness and novelty remain hypotheses.

## Build behavior

CMake always builds the C11 CPU library. When `QS_ENABLE_CUDA=ON`, it checks for a CUDA compiler and adds CUDA targets only when one is found. No GPU architecture is hardcoded. Runtime device details are queried from the executing CUDA runtime.

## CUDA implementation boundary

`include/qs_cuda.h` is the host-facing C ABI; CPU interfaces remain in `qs_math.h`, `qs_poly.h`, and `qs_ntt.h`. CUDA dispatch functions accept host pointers and return status codes. They allocate device buffers, transfer operands, launch kernels, copy results back, synchronize through the result copy, and release all allocations. Polynomial multiplication reuses six device buffers across its forward transforms, base multiplication, and inverse transform.

The basic CUDA NTT uses one thread per butterfly. Each stage launches one block of 128 threads; thread `t` maps to group `t / len`, offset `t % len`, and coefficient pair `start = group * 2*len`, `start+offset`. A separate ordered kernel launch per stage preserves the CPU loop dependencies. Forward stages use lengths 128 down to 2 and twiddle indices in increasing FIPS order; inverse stages use lengths 2 up to 128 and twiddles in reverse, followed by scaling by 3303. The base-multiplication kernel uses one thread for each adjacent coefficient pair and the corresponding `gamma_i` in `X^2-gamma_i`.

Polynomial add, subtract, and reduction use one thread per coefficient (256 threads for a single polynomial). CUDA sources are not verified until configured with NVCC, built, and run on an NVIDIA GPU. The CUDA CTest returns the standard skip code when no runtime device is available; a skipped test is not a correctness pass.
