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
- Five independent process launches at code commit `9ec5909e11845f3b6911607ca4543464db37d0f7`
  additionally fixed the full-cohort roster before honest encryption, bound the
  recovered 10-coordinate plaintext to the board, and completed five
  candidate-bound masked projections.
- All five launches passed all release attacks and the post-commit aggregate
  check. The measured integration-path mean was 0.4742 s with sample standard
  deviation 0.0148 s (range 0.4607--0.4965 s).
- That path includes BFV encryption/addition, in-process roster and candidate
  certificates, loopback-mTLS partial-decryption requests, fusion,
  commit/reveal, five pairwise-masked responses, and verification. It excludes
  local training, WAN, multi-host fault domains, and serialization outside the
  measured calls. The post-commit benchmark clients run in process and use
  X25519 pairwise masks. The formal protocol uses committed Shamir offsets.
- The hash-bound aggregate is
  `evidence/bfv_integrated_smoke_v2_5runs.json`; individual result directories
  remain ignored.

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
`ad405592ad9bb89eb48e09bd81d61630b2cb55a3`.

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

## Automated tests

The recorded real-threshold fast-suite run passed 22 tests. Coverage includes protocol order, release authorization, public-challenge attack regression, pairwise-mask cancellation, certified plaintext binding, Paillier threshold subset behavior, BFV framing validation, and process-specific runtime configuration. The legacy repository regression suite separately passed 21 tests. Unit tests use a 128-bit Paillier modulus for execution speed. The component experiment uses a requested 3072-bit modulus.

The machine-readable `evidence/paper_artifact_manifest.json` identifies every
adopted legacy training run, raw source hash, derivation rule, estimate/lower-
bound exception, scalability source, attack source, rendered-figure hash, and
the current regression environment. The source archive includes the manifest and summarized evidence; the manifest
identifies the separately stored raw logs by path and hash.
