# Problem statement

ML-KEM is a standardized key-encapsulation mechanism whose polynomial arithmetic and sampling offer workloads suitable for parallel execution. This project will investigate how those workloads map to GPU architectures while preserving the algorithms and outputs specified by NIST FIPS 203.

The engineering problem is to develop a maintainable C11 CPU reference and CUDA C++ implementations, then measure correctness and performance across ML-KEM-512, ML-KEM-768, and ML-KEM-1024. The intended study includes NTT and inverse NTT, modular and polynomial arithmetic, memory behavior, kernel fusion, batch scaling, and CPU-GPU partitioning.

The initial milestone is deliberately narrower: portable modular arithmetic modulo 3329, tests, optional CUDA discovery, and a minimal CUDA smoke path. It does not implement an NTT or any complete ML-KEM operation. No security or certification claim follows from this prototype.
