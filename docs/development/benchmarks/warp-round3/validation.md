# Validation of round 3

The main CUDA run passed all 50 Warp checks; the CPU run passed all 12 existing
recursive JAX checks. Both then found that the new solve test passed an Equinox
bound method directly to `jax.jit`, which requires a hashable callable. Wrapping
the call in a lambda fixed the test. The three solve checks then passed on both
CPU and CUDA. No production change was needed. Native Warp CPU checks: 3 passed.

After removing the size-based solver cutoff, the three CUDA solve checks
passed again with Cholesky. CPU production source was restored byte-for-byte
to the previously measured implementation.

The implementation is commit `6461b2c4`; benchmark contention detection is
commit `71190697`. Each JSON benchmark also records source
hashes. Final interleaved comparisons against `origin/main` are stored one
directory above this log.
