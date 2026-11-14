# Workload provenance

The model-sized cryptographic benchmarks use the exact tensor counts in `global_model_state` from the three listed remote server checkpoints. The manifest records the checkpoint byte size and SHA-256 so a result cannot silently move to a different model.

Paillier planning uses the legacy no-carry packing rule with 8 clients and 16-bit quantization: 22 bits per packed slot, a 64-bit headroom, and 136 values per requested 3072-bit modulus. The benchmark must still record the actual generated modulus bit length. BFV planning uses 8192 packed slots under the tested OpenFHE context.

The tensor count establishes workload size only. A paper performance run must additionally record the exact binary, dependency versions, idle-server condition, repetition count, and raw timing logs.
