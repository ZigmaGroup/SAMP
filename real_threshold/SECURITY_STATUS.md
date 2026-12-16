# Security model and implementation

The components execute as separate processes on one trusted physical host and
within one Unix account. The operating system, administrator, and local key
storage are trusted. Loopback mutual TLS authenticates service connections;
the host remains one administrative domain.

| Component | Implemented behavior | Configuration and assumptions |
|---|---|---|
| Paillier | TNO DKG, per-process `PaillierSharedKey`, partial exponentiation, and combination from any tested 3-of-4 subset | Separate component; semi-honest DKG participants and dishonest minority |
| BFV | Three OpenFHE processes generate and retain local secret contributions, then perform lead/main partial decryption and fusion | `HEStd_128_classic`, `NOISE_FLOODING_MULTIPARTY`, `SetThresholdNumOfParties(n)`; n-of-n key generation resharing 2-of-3, Lagrange-scaled partials for a fixed `S` (see below) |
| BFV key recovery test | C++ `ShareKeys`/`RecoverSharedKey` recovery of an absent party's whole key | Separate 2-of-3 component test; not used by the service, which decrypts t-of-n with Lagrange-scaled shares |
| Share-release authorization | Check that the committed set is a cohort subset of size at least `n_min = t - 1 + h_min`, quorum certificates, client signatures, and recomputed aggregate ciphertext; one candidate per round | Singleton manifests, target substitutions, and modified aggregates receive zero shares in the recorded tests; a second subset in the same round receives zero shares in `test_bfv_party_service.py` |
| Replay and restart | Persist candidate digests and partial decryptions; identical retries return cached values | Conflicting predecessors are rejected after restart |
| Witness services | Four durable processes with a three-signature quorum and anti-equivocation state | Single-host execution and loopback mTLS 1.3 |
| Small-vector post-commit check | Fix roster before encryption and candidate before commit/reveal; verify five signed masked projections | In-process benchmark clients; X25519 pairwise masks |
| BFV FL bridge | Training, signed encryption, certified aggregation, partial decryption, fusion, model update, and evaluation | Full model and complete configured cohort; selection and sparsification are rejected |
| Client signing keys | Each client IPC configuration names its own key; the server configuration contains public material | Same-account filesystem access follows the trusted-host assumption |
| Full protocol state machine | Typed records, canonical encoding, stage order, signatures, checkpointed quorum certificates, and recovery verification | Proof checks use abstract interfaces; the unimplemented joint-proof adapter rejects verification |
| State persistence | Atomic replacement, corruption hashes, quorum-signature verification, and optional trusted-head checks | Rollback detection requires externally trusted state and board anchors |

## Threshold BFV: t-of-n through resharing

The paper defines threshold decryption over a decryption set `S` fixed
before any share is released, `|S| >= t`: each member multiplies its Shamir
key share by the Lagrange coefficient for `S` and then adds flooding noise.
The OpenFHE BFV service implements this as follows:

- key generation is the chained n-of-n additive OpenFHE protocol (`KeyGen`,
  then `MultipartyKeyGen` on the previous public key), so the joint secret is
  `s = sum_i s_i`; the context sets `SetThresholdNumOfParties(n)`;
- each holder then Shamir-shares `s_i` t-of-n over `R_Q` with our own sharing
  (`real_threshold/cpp/samp_bfv_shamir.cpp`; any `1 <= t <= n`, not limited
  by `ShareKeys`) and seals the share for holder `j` with AES-256-GCM under a
  pairwise key from static X25519 keys in the holder registry; the associated
  data binds context, joint public key, `t`, `n`, and the pair `(i, j)`; the
  coordinator only relays; holder `j` stores `s_j = sum_i f_i(j)` and deletes
  its additive secret;
- the coordinator fixes `S` in the certified candidate entry, the holder
  binds `S` into its authorization and its durable release record, refuses
  if it is not in `S`, multiplies `s_j` by `lambda_j^S` per RNS tower, and
  calls the stock `MultipartyDecryptLead` (smallest member of `S`) or
  `MultipartyDecryptMain`; the noise is added after the multiplication, so
  the partial is `lambda_j^S s_j c_1 + e`, and `MultipartyDecryptFusion` of
  the `|S|` partials decrypts.

State-machine release (`/sm-partial-decrypt`): the holder restores the round
state from the wire, verifies its complete stage-certificate chain against
the witness registry, checks the epoch's key holders, threshold, and
joint-public-key digest against its own, requires a decryption-set stage
(`UPLOADS_FIXED` or a re-fix) with itself in `S`, verifies the M_e commitment
and upload signatures, recomputes `c` from the M_e uploads, and records
`(round, H(c), S, tau_ct)` in its durable release log before the partial
leaves (one sum per round, one release per `(round, S)`, at most
`1 + MAX_DECRYPTION_SET_REFIXES` sets). Both release endpoints write the
same per-holder log (`release-log.json`, keyed by round, the sum identified
by `domain_hash("SAMP-AGGREGATE-CIPHERTEXT", c)`), so one sum per round holds
across them; `/partial-decrypt` additionally allows only one `S` per round.
A pre-existing `release-state.json` is folded into the log at startup. The
log is per holder share, not per epoch: round ids must be unique for the
lifetime of a share. The returned record is Ed25519-signed
and carries no validity proof. `g1_bfv_smoke.py` drives four G1 scenarios
through this endpoint; its NIZKs (upload, offset, partial decryption, tag,
final) are assumed, and its clients run in the coordinator process.

Limitations: resharing is not verifiable (no commitments to the shared
polynomials), so key holders are trusted to share honestly, consistent with
the semi-honest key-holder model; the holder registry (X25519 keys) is static
deployment configuration. The recorded deployments use `t = 2`, `n = 3`. The
C++ `bfv_threshold_aborts.cpp` test remains a separate key-recovery
component (`RecoverSharedKey` reconstructs an absent party's whole key).

The formal SAMP protocol uses committed Shamir offsets and a joint commitment
and proof backend for uploads, aggregate offsets, and tags. Those proof
interfaces are specified in [backend requirements](../docs/BACKEND_REQUIREMENTS.md).
The BFV service smoke and the abstract state-machine runtime are separate
execution paths. Their test configurations and measured stages are recorded
in [EVIDENCE.md](EVIDENCE.md).
