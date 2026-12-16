# Recorded component and integration experiments

The following component and integration runs were executed on the experiment server on 2026-09-02. The included JSON summaries record configurations, outcomes, source commits, and hashes. Individual run directories and training logs are stored separately from this source archive.

## BFV key-holder service, attacks, and integrated post-commit smoke

Command: `python -m real_threshold.bfv_service_smoke` using three key-holder processes and mutual TLS 1.3.

- OpenFHE mode: `HEStd_128_classic`, `NOISE_FLOODING_MULTIPARTY`.
- Singleton manifest containing only the target client's valid ciphertext: 0/3 shares released.
- Target-client ciphertext substituted for the certified full-cohort aggregate: 0/3 shares released.
- Honest aggregate plus an encrypted nonzero delta: 0/3 shares released.
- Authorized aggregate: 3/3 partial decryptions released and fused to the expected 10-coordinate vector.
- Same candidate replay: all services returned cached partials.
- One service restart: key state and cached partial restored; a different predecessor public key was rejected.
- Twelve independent process launches (2026-12-15, local macOS M1;
  projection count and modulus read from the protocol configuration, s = 9
  over 2^31-1) additionally fixed the full-cohort roster before honest
  encryption, bound the recovered 10-coordinate plaintext to the board, and
  completed nine candidate-bound masked projections.
- All twelve launches passed all release attacks (singleton manifest, target
  substitution, homomorphic modification: 0 shares released in each of the
  12 runs) and the post-commit aggregate check. The measured integration-path
  mean was 0.7128 s with sample standard deviation 0.3471 s (range
  0.4930--1.6759 s; the machine was not otherwise idle, so treat the timing
  as functional evidence only).
- That path includes BFV encryption/addition, in-process roster and candidate
  certificates, loopback-mTLS partial-decryption requests, fusion,
  commit/reveal, nine pairwise-masked responses, and verification. It excludes
  local training, WAN, multi-host fault domains, and serialization outside the
  measured calls. The post-commit benchmark clients run in process and use
  X25519 pairwise masks. The formal protocol uses committed Shamir offsets.
- The hash-bound aggregate is
  `evidence/bfv_integrated_smoke_v2_12runs.json`; individual result directories
  remain ignored. The earlier five-launch aggregate at `9ec5909` (s = 5,
  0.4742 s mean) is superseded and kept in
  `evidence/bfv_integrated_smoke_v2_5runs.json` for history.

## Dropout-tolerant end-to-end smoke: state machine with t-of-n BFV key holders

Command: `python -m real_threshold.g1_bfv_smoke --runs 5` (clean tree), on a local macOS 14.4
arm64 machine with Python 3.12 and OpenFHE 1.5.1 (not the experiment server).
Three key-holder processes over mutual TLS 1.3 run chained key generation and
2-of-3 resharing (keygen 0.055 s, resharing 0.117 s); six clients
(simulated in the coordinator process), h_min = 2 (n_min = 3), d = 32, P1
(s = 9, q_v = 2^31 - 1), BFV ring dimension 8192. Every stage is certified by
a 4-witness quorum (f = 1); every release comes from a certified round state.
Real: BFV encryption, the exact sum over M_e, Lagrange-scaled threshold
decryption, Ed25519 signatures, split Pedersen commitments, sealed share
bundles, masked tags and the projection check, and the fallback check.
Assumed: the upload, offset, partial-decryption, tag, and final NIZKs.

| Scenario | Path | \|M_e\| | Decryption sets | Partials released | Wall time, median (min--max) |
| --- | --- | --- | --- | --- | --- |
| (a) no dropout | fast | 6 | {c0, c1} | 2 | 0.980 s (0.961--1.075) |
| (b) 2 clients drop before upload | fast | 4 of 6 committed | {c0, c1} | 2 | 0.891 s (0.839--0.901) |
| (c) 1 contributor drops before its tag | fallback | 6 | {c0, c1} | 2 | 1.031 s (1.003--1.134) |
| (d) c1 in S is killed | fast | 6 | {c0, c1} -> {c0, c2} | 3 | 1.243 s (1.201--1.299) |

- All 20 rounds reached `ACCEPTED`; each recovered sum equals the plaintext
  sum over M_e.
- In (d) c0 released for S = {c0, c1} before c1's failure was observed, then
  for S' = {c0, c2}; the threshold-decryption phase took 0.625 s (median)
  against 0.344 s in (a). The killed holder restarted from its persisted
  Shamir share before the next run.
- Holder release records: per round at most one release per (round, S);
  c0 holds two sets for each (d) round, every other entry at most one.
- Client setup (Pedersen commitments, sealed bundles, BFV encryption for six
  clients) is about 0.5 s of each round; the fallback verification adds
  0.11 s over the fast path.
- The hash-bound record is `evidence/g1_bfv_smoke_5runs.json`.
- The wall times above include all six clients' setup. The smoke now reports
  the round latency without any client's own work, each client's steps per
  client, the per-round latency (`end_to_end_round_seconds`: the phases plus
  the slowest contributor's encryption, tag, member offset sum and fallback
  opening; commitments and share sealing excluded), the dropout-detection
  settings (`configuration.dropout_detection`), and each
  scenario's overhead over (a) in the same run
  (`timing_scope` in `g1-smoke.json`); the paper's server measurements are
  produced by `scripts/paper_rerun_server.py` (stage `g1`).

## Legacy FL bridge

Normal one-round MNIST run (`n=4`, batch size 64):

- Completed signed client encryption, witness-certified manifest/candidate, exact release gates, three real BFV partial decryptions, fusion, model update, and evaluation.
- Server accuracy after the single training round: 97.11%.
- Logged round wall time: 310.43 s.
- Ciphertext uplink: 9,473,448 bytes.
- Run count: one; seed: 42.

Large-batch connectivity smoke (`n=4`, batch size 15,000):

- Completed in 14.57 s.
- Maximum client BFV encryption: 0.3827 s.
- Certified aggregation, key-holder requests, partial decryption, and fusion: 1.3828 s.
- Ciphertext uplink: 9,473,448 bytes; 3/3 parties released shares.
- The batch-size-15000 connectivity run recorded 0% accuracy; its configuration differs from the batch-size-64 training run above.

## Seed-controlled protocol regression

Command: `python -m real_threshold.run_protocol_regression` at source commit
`ad405592ad9bb89eb48e09bd81d61630b2cb55a3` (five projections; today's
`--legacy-s5`).

- Twelve distinct seeds (`42000`--`42011`), 8 clients, dimension 16,
  verification field `2^31-1`, and five projections.
- Legacy target-ciphertext recovery: 12/12 reproduced.
- Hardened target-ciphertext release gate: 12/12 blocked before shares.
- Hardened aggregate-plus-one release gate: 12/12 blocked before shares.
- Legacy public-challenge orthogonal forgery: 12/12 accepted.
- The same deltas under post-commit challenges: 12/12 rejected.
- Honest hardened transcripts: 12/12 accepted.
- Per-seed vectors, deltas, outcomes, parameters, command, timestamp, and source
  commit are retained in `evidence/protocol_regression_12seeds.json`.

This functional harness uses ideal additive-ciphertext semantics to exercise
the signed-manifest release gate and masked projection verifier.

The record above is the legacy five-projection run; reproduce it with
`python -m real_threshold.run_protocol_regression --legacy-s5`. The command
without the flag now runs P1 (s = 9) and writes
`evidence/protocol_regression_12seeds_s9.json`; the paper cites the s = 9 run
produced by `scripts/paper_rerun_server.py` (stage `attacks`).

## Automated tests

The recorded real-threshold fast-suite run passed 22 tests. Coverage includes protocol order, release authorization, public-challenge attack regression, pairwise-mask cancellation, certified plaintext binding, Paillier threshold subset behavior, BFV framing validation, and process-specific runtime configuration. The legacy repository regression suite separately passed 21 tests. Unit tests use a 128-bit Paillier modulus for execution speed. The component experiment uses a requested 3072-bit modulus.

The machine-readable `evidence/paper_artifact_manifest.json` identifies every
adopted legacy training run, raw source hash, derivation rule, estimate/lower-
bound exception, scalability source, attack source, rendered-figure hash, and
the current regression environment. The source archive includes the manifest and summarized evidence; the manifest
identifies the separately stored raw logs by path and hash.
