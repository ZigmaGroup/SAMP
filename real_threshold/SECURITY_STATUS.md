# Security model and implementation

The components execute as separate processes on one trusted physical host and
within one Unix account. The operating system, administrator, and local key
storage are trusted. Loopback mutual TLS authenticates service connections;
the host remains one administrative domain.

| Component | Implemented behavior | Configuration and assumptions |
|---|---|---|
| Paillier | TNO DKG, per-process `PaillierSharedKey`, partial exponentiation, and combination from any tested 3-of-4 subset | Separate component; semi-honest DKG participants and dishonest minority |
| BFV | Three OpenFHE processes generate and retain local secret contributions, then perform lead/main partial decryption and fusion | `HEStd_128_classic`, `NOISE_FLOODING_MULTIPARTY`; online Python service requires 3-of-3 |
| BFV dropout test | C++ `ShareKeys`/`RecoverSharedKey` recovery | Separate 2-of-3 component test |
| Share-release authorization | Check the complete cohort, quorum certificates, client signatures, and recomputed aggregate ciphertext | Singleton manifests, target substitutions, and modified aggregates receive zero shares in the recorded tests |
| Replay and restart | Persist candidate digests and partial decryptions; identical retries return cached values | Conflicting predecessors are rejected after restart |
| Witness services | Four durable processes with a three-signature quorum and anti-equivocation state | Single-host execution and loopback mTLS 1.3 |
| Small-vector post-commit check | Fix roster before encryption and candidate before commit/reveal; verify five signed masked projections | In-process benchmark clients; X25519 pairwise masks |
| BFV FL bridge | Training, signed encryption, certified aggregation, partial decryption, fusion, model update, and evaluation | Full model and complete configured cohort; selection and sparsification are rejected |
| Client signing keys | Each client IPC configuration names its own key; the server configuration contains public material | Same-account filesystem access follows the trusted-host assumption |
| Full protocol state machine | Typed records, canonical encoding, stage order, signatures, checkpointed quorum certificates, and recovery verification | Proof checks use abstract interfaces; the unimplemented joint-proof adapter rejects verification |
| State persistence | Atomic replacement, corruption hashes, quorum-signature verification, and optional trusted-head checks | Rollback detection requires externally trusted state and board anchors |

The formal SAMP protocol uses committed Shamir offsets and a joint commitment
and proof backend for uploads, aggregate offsets, and tags. Those proof
interfaces are specified in [backend requirements](../docs/BACKEND_REQUIREMENTS.md).
The BFV service smoke and the abstract state-machine runtime are separate
execution paths. Their test configurations and measured stages are recorded
in [EVIDENCE.md](EVIDENCE.md).
