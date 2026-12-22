# AWACS architecture

AWACS is implemented as a CUDA host dispatch policy. Arithmetic kernels remain unchanged. Existing public CUDA entry points remain available and retain their original unchunked behavior. New `qs_cuda_awacs_*` entry points accept a fixed or rule-based policy and optional explicit chunk size.

## Typed descriptors and capability validation

`qs_awacs_workload_t` carries operation, polynomial and batch counts, coefficient count, device ID and latency/throughput objective. `qs_awacs_configuration_t` carries single/batch variant, chunk size, polynomials per block, launch-family ID and supported/validated flags. `qs_awacs_decision_t` reports policy/version/status, operation, workload counts, selected chunk and device. These are C ABI types in `include/qs_cuda.h`.

`qs_awacs_select_configuration` rejects invalid enum values, zero or inconsistent counts, coefficient counts other than 256, invalid devices, batch counts exceeding current integer/grid constraints, and devices that cannot launch the current 256-thread coefficient kernels. `qs_awacs_validate_configuration` checks selected launch ID, variant/count consistency, one polynomial per block, and chunk range. Only `fixed128x256` is registered and marked validated. The selector queries CUDA device properties; it does not infer capabilities when the query fails.

## Policies and decision flow

The fixed policy selects the current single implementation when count is one, otherwise the current one-polynomial-per-block batch implementation. Its chunk is the full count. The rule-based policy uses the same single/batch mapping, and for throughput workloads above 16 selects chunks of 16; otherwise it selects the full batch. This is a deterministic heuristic, not evidence that 16 is faster. Explicit chunk size can override the selected size after validation.

Flow: validate workload and target device → choose policy chunk and existing single/batch variant → validate against the registered capability → dispatch operation. Invalid requests return `-1`; no unsupported geometry is silently accepted. No alternative block geometry is registered. The AWACS execution wrappers optionally return decision metadata to the caller for logging.

## Supported configurations

- Existing single polynomial path: fixed 128-thread butterfly/component and 256-thread coefficient kernels.
- Existing batch path: same kernel families, one polynomial per block.
- Host chunking over the existing batch path: positive chunk size no larger than count, consecutive slices, final partial chunk supported.

Unsupported: altered thread counts, multiple polynomials per block, arbitrary grid size, shared-memory/fused/warp variants, and measurement-guided selection. These require separately implemented, tested mappings or measured records. There is no standalone batched base-multiply public host API; polynomial multiplication selects and invokes the existing batched base-multiply stage as part of its sequence.

## Chunked execution and scratch

AWACS transform dispatch allocates device input/output buffers sized to the selected chunk once, then reuses them for each consecutive slice. Polynomial multiplication similarly allocates five chunk-sized buffers once and reuses them. Inputs are copied from `input + offset`; paired product operands use the same offset, preserving pairing. Each chunk is fully copied back before advancing. The final chunk uses its actual length, so kernels receive no out-of-range batch count. The implementation uses existing synchronous copies and the default stream, not multiple streams.

The legacy APIs are unchanged and remain unchunked. The new AWACS APIs are opt-in. Chunking is valid because each polynomial is independent; it may add launch and copy overhead and must be measured for each workload.

## Limitations

Fixed and rule-based policies currently share the same kernel geometry. Their only meaningful strategy difference is host chunk size, and the fixed baseline can be selected with an explicit chunk to compare alternatives. No performance claim follows from selection. Device compilation/runtime validation is required before marking this implementation GPU-validated.
