# Documentation

| Document | Contents |
|---|---|
| [Experiment commands](../COMMANDS_REFERENCE.md) | Training, baselines, attacks, scalability, and exports |
| [Checkpoint and resume](CHECKPOINT_RESUME.md) | Round-boundary training checkpoints |
| [BatchCrypt-style baseline](BATCHCRYPT_IMPLEMENTATION.md) | Centralized Paillier aggregation path |
| [CKKSA](../ckksa/README.md) | Asynchronous CKKS baseline |
| [Masking baseline](../src/bbglr/README.md) | Bonawitz-style simulator |
| [SAMP sensitivity](SAMP_SENSITIVITY_README.md) | Paillier aggregation sensitivity experiments |
| [Sensitivity experiments](SENSITIVITY_EXPERIMENT.md) | Functional aggregation experiments |
| [Backend requirements](BACKEND_REQUIREMENTS.md) | Commitment and proof interfaces |
| [Joint backend security experiment](JOINT_BACKEND_SECURITY_EXPERIMENT.md) | Joint extraction, equivocation, and proof simulation experiment |
| [Protocol state machine](PROTOCOL_STATE_MACHINE.md) | Records, transitions, invariants, and retry rules |
| [State-machine implementation](STATE_MACHINE_IMPLEMENTATION_STATUS.md) | Implemented components and test coverage |
| [Threshold components](../real_threshold/README.md) | Paillier and BFV setup and commands |
| [Security model](../real_threshold/SECURITY_STATUS.md) | Trust assumptions and component behavior |
| [Recorded experiments](../real_threshold/EVIDENCE.md) | Test configurations, outcomes, and provenance |
| [MSM micro-benchmark](../benchmarks/msm_bls12_381/README.md) | BLS12-381 G1 MSM at d = 472,756 (arkworks) |
| [Projection-check latency](../benchmarks/projection_check/README.md) | Client tag check: paper path for s = 1, 5, 9; current XOF flow for s = 9 |
| [Server environment](SERVER_ENVIRONMENT.md) | Venvs, OpenFHE and C++ helper build, Rust, datasets, resources for the rerun |
