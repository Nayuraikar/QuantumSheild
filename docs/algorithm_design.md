# Algorithm design status

This document records the planned decomposition. It does not describe completed ML-KEM functions.

## Current implementation

The C11 math module maps signed 64-bit operands to canonical residues modulo `q = 3329`. Addition, subtraction, and multiplication first reduce both inputs, keeping intermediate values bounded; reduction uses signed remainder followed by a correction for negative values. This behavior is unchanged. Tests cover zero, modulus boundaries, negative values, and the signed 64-bit extremes.

Polynomials use `qs_poly_t`, a 256-element array of signed 16-bit coefficients. Inputs may be any representable `int16_t` values; arithmetic outputs are canonical in `[0, q)`. `qs_poly_add` and `qs_poly_sub` are coefficient-wise in `R_q = Z_q[X]/(X^256 + 1)`. `qs_poly_mul` computes the ring product through the ML-KEM NTT and inverse NTT; it does not substitute cyclic convolution or coefficient-wise NTT multiplication.

## FIPS 203 transform derivation

FIPS 203 Sections 4.3–4.3.1 define `R_q = Z_q[X]/(X^256 + 1)` and its NTT representation as 128 degree-one residues, stored as adjacent coefficient pairs. The corresponding product ring uses quadratic moduli `X^2 - gamma_i`, with `gamma_i = zeta^(2*BitRev7(i)+1) mod q`. FIPS 203 Appendix A gives these values; the implementation derives them from the specified root `zeta = 17` and seven-bit reversal rather than keeping a second copied table.

Forward transform follows Algorithm 9: initialize `i=1`; for `len = 128, 64, ..., 2`, walk blocks of `2*len`, use `zeta^BitRev7(i) mod q`, increment `i`, then apply `t=zeta*f[j+len]`, `f[j+len]=f[j]-t`, `f[j]=f[j]+t`, all modulo `q`. The output is in the FIPS pair ordering and is not a conventional bit-reversed full 256-point transform.

Inverse transform follows Algorithm 10: initialize `i=127`; for `len = 2, 4, ..., 128`, walk blocks, use the same twiddle sequence in reverse, apply `f[j]=t+f[j+len]` and `f[j+len]=zeta*(f[j+len]-t)`, then multiply all 256 entries by `3303`, which is `128^-1 mod 3329`. The factor is 128 because the transform has 128 quadratic components.

For each adjacent pair, `BaseCaseMultiply(a0,a1,b0,b1,gamma)` computes `c0=a0*b0 + gamma*a1*b1` and `c1=a0*b1 + a1*b0`, modulo `q`. `qs_ntt_multiply` uses one such operation per `gamma_i`. Therefore `qs_poly_mul(a,b)` is `NTT^-1(MultiplyNTTs(NTT(a),NTT(b)))`, the product in `R_q`.

The polynomial tests include direct reference outputs for the constant polynomial and `X^2` transform (the latter checked against the FIPS Appendix A gamma values), transform/inverse consistency over signed representatives, base-case arithmetic, and a schoolbook negacyclic convolution oracle. The oracle is test-only; production polynomial multiplication follows the NTT representation above.

## Initial CUDA mapping

The CUDA implementation mirrors the C reference without changing it. Device modular operations reduce signed inputs to canonical residues before addition, subtraction, or multiplication. This bounds sums below `2q` and products below `q^2`, so the `int64_t` multiply intermediate cannot overflow. Polynomial inputs use the same signed 16-bit representation and are reduced by a coefficient kernel before each NTT transform.

The basic transform assigns one thread to each of the 128 butterflies in a stage. For stage length `len`, thread `t` selects `group=t/len`, `offset=t%len`, and `j=2*len*group+offset`. All threads read/write disjoint butterfly pairs within a stage. Separate launches in the same stream impose stage ordering. Twiddles are computed from `17^BitRev7(i) mod q`; the forward stage base advances by the number of groups, and inverse traversal decrements that sequence. Quadratic base multiplication maps one thread to each of 128 components, reduces signed inputs, and computes `c0=a0*b0+gamma*a1*b1`, `c1=a0*b1+a1*b0` modulo q. Polynomial multiplication keeps input and three intermediate buffers resident through the whole transform/base-multiply/inverse sequence.

Host dispatch accepts ordinary CPU `qs_poly_t`/integer pointers, allocates device buffers, copies inputs, launches the relevant kernels on the default stream, copies output back (which synchronizes the work), and frees every allocation. This first path favors directness and correctness; it does not fuse stages, use shared memory, or retain allocations across separate API calls. The CUDA implementation has not been compiled or run on this macOS host because NVCC and an NVIDIA GPU are absent.

## Planned decomposition

Implement independently testable components in this order: parameter and representation definitions; modular arithmetic and polynomial operations; exact standardized NTT/inverse NTT; sampling and symmetric primitives; encoding, decoding, compression and decompression; then key generation, encapsulation, decapsulation, and required ciphertext validation/implicit rejection. Keep the C implementation as a reference for each CUDA component.

Future CUDA variants should remain separately identifiable: shared-memory NTT, fused NTT, and batched polynomial kernels. AWACS can select only among implemented and measured choices. Its initial rule-based behavior and fixed-configuration baselines should be logged so decisions can be reproduced.

Every operation must follow FIPS 203, including exact sampling, arithmetic domains, and serialization. No NTT implementation or complete KEM operation is present in this initial milestone.
