# AWACS implementation status

## Implemented

- C ABI workload, configuration, policy, objective, launch-family and decision descriptors.
- Fixed and rule-based selection, with version 1 retaining chunk 16 for throughput batches above 16.
- Opt-in AWACS forward/inverse and polynomial-multiplication APIs with validated chunking and partial tails.
- Existing CUDA correctness coverage for selector rejection, chunked transforms and paired polynomial multiplication.
- The existing `qs_cuda_benchmark` now sweeps explicit supported chunk sizes, fixed default selection and rule-based selection for forward NTT, inverse NTT and polynomial multiplication.
- The benchmark has a reusable device-resident complete-chunk kernel path, correctness gates, event timing, public API wall timing, selector-only timing, deterministic interleaved case order, raw CSV observations, unique run directories and device/compiler/revision metadata.
- Experiment protocol and Kaggle execution guide.

## Validation status

Implementation and validation are separate. This machine has no CUDA compiler/device available in this work cycle, so the new benchmark CUDA source has not been CUDA-compiled or executed. No GPU performance result or support for the chunk-16 heuristic is claimed. Run the documented Kaggle build, CTest, direct CUDA test and benchmark commands before marking those capabilities CUDA-validated or experimentally supported.

CPU-only configure/build/tests are the available local validation path. CPU tests do not compile CUDA translation units. The pre-existing user-provided untracked audit documents were preserved.

## Remaining limitations

- The CSV retains raw observations; the executable prints mean, median, population standard deviation, min, max and P95, but does not write a separate summary file.
- Explicit chunk selector overhead is not separately timed as a selection-plus-override operation. Explicit override and validation are included in public API end-to-end timing; selector-only timing is the raw AWACS selector call.
- Results should be analyzed by matching operation, batch, metric and boundary. The benchmark does not make an acceptance decision or alter selector behavior.
- No shared-memory, fused or alternate-geometry kernels were added.
