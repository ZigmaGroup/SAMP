# SAMP state-machine implementation

The state machine enforces the public transcript sequence and delegates
cryptographic proofs to backend interfaces. The joint proof backend is
unimplemented; the default adapter returns rejection for proof and final
consistency checks.

| Component | Implementation | Tests and execution conditions |
|---|---|---|
| Typed records and stage order | `state_machine.py` | Epoch/round binding, digest chains, ranges, identity sets, abort, and retry |
| Canonical serialization | `state_machine_wire.py` | Duplicate/unknown fields, malformed values, and inconsistent histories |
| Atomic public-state checkpoints | `state_machine_store.py` | Corruption checks and externally anchored trusted-head checks |
| Stage certificates and recovery | `state_machine_runtime.py` | Ed25519 quorum signatures, certificate chains, snapshot bindings, and fatal certificate failures |
| Authentication | `Ed25519StateMachineBackend` | Valid signatures and modified, missing, or cross-identity signatures |
| Board adapter | `QuorumStageCertifier` and in-process `QuorumBoard` | Trusted-host certification and recovery |
| Upload, offset, and tag relations | Abstract backend methods | Typed statements, bindings, and rejection by the unavailable backend |
| Threshold ciphertext release | Separate BFV service and release gate | Full-cohort manifests and independently recomputed ciphertext sums |
| Candidate and beacon order | State transitions and record bindings | Premature candidates, changed candidates, and incorrect beacon bindings |
| Complete accepted state sequence | Noncryptographic unit-test adapter | Control-flow coverage through `ACCEPTED` |
| Abort and retry | Terminal abort plus fresh round/store | Missing uploads abort the fixed roster; membership changes require a new epoch and DKG |

The BFV service uses a separate integration path. Connecting it to the full
state machine requires the joint upload, aggregate-offset, and tag proof
backend and a verifiable partial-decryption adapter.

Tests are in `real_threshold/test_state_machine.py`,
`real_threshold/test_state_machine_io.py`, and
`real_threshold/test_state_machine_runtime.py`. They cover missing, duplicate,
extra, unregistered, and replayed identities; wrong manifest and authorization
digests; ciphertext substitution; insufficient shares; malformed storage;
tampered certificates; conflicting board heads; and fresh retry after abort.
