# ML-KEM specification reference

The authoritative source for this project is [NIST FIPS 203](https://doi.org/10.6028/NIST.FIPS.203). Implementations must follow its algorithms and normative requirements; this summary is not a substitute for the standard.

Common polynomial parameters are degree `n = 256` and modulus `q = 3329`. The parameter sets use `k = 2` for ML-KEM-512, `k = 3` for ML-KEM-768, and `k = 4` for ML-KEM-1024. Other parameter values and algorithm details must be taken directly from the current FIPS 203 text rather than inferred or recreated from memory.

The eventual implementation must cover key generation, encapsulation, and decapsulation, including matrix/noise sampling, SHA3/SHAKE, polynomial operations, transforms, encoding/decoding, compression/decompression, and ciphertext validation with implicit rejection as specified. It must be checked against official test vectors and an independent trusted implementation.

Current status: modular arithmetic, polynomial operations, and the FIPS 203 NTT foundation are implemented. No complete ML-KEM behavior, conformance, certification, or production security is claimed.
