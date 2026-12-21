# Research questions and gap

This project proposes to study the practical mapping of ML-KEM polynomial workloads to GPU execution configurations, including transform variants, memory placement, fusion, batching, and heterogeneous CPU-GPU execution. AWACS names the planned adaptive selector that will choose among measured configurations based on workload and device characteristics.

These are research questions, not established findings. No claim is made here that the selector, a kernel design, or the overall project is novel or faster than prior work. A defensible gap statement requires a literature review covering GPU implementations of lattice-based and post-quantum cryptography, NTT algorithms, GPU scheduling/autotuning, and current ML-KEM implementations. It should document search sources, dates, inclusion criteria, and the exact distinction from each closest result.

The evaluation should compare AWACS with transparent fixed-configuration baselines, including CPU sequential, multicore CPU where implemented, and separately identified CUDA variants. Correctness must be established independently of speed. Results should include hardware/software metadata and repeatable measurement procedures; no result should be inferred from an unexecuted configuration.
