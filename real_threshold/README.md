# Threshold-encryption components

This directory contains independent Paillier and BFV components and the
abstract SAMP protocol state machine.

- **Paillier:** TNO-MPC distributed key generation, per-process
  `PaillierSharedKey` objects, partial exponentiation, and combination from
  any tested 3-of-4 subset. This is a standalone component.
- **BFV:** OpenFHE 1.5.1 multiparty BFV with `HEStd_128_classic` and
  `NOISE_FLOODING_MULTIPARTY`. Three processes perform chained key generation
  and retain local secret contributions.
- **Authorization:** four durable witness processes certify manifests and
  candidates. Each key holder checks client signatures, quorum certificates,
  that the committed set is a subset of the configured cohort with at least
  `n_min = t - 1 + h_min` clients (`--threshold`, `--min-honest`), the exact
  homomorphic ciphertext sum, and that it has released for no other candidate
  in the same round.
- **FL bridge:** `--real_threshold_services True` connects the BFV services
  to `client.py` and `server.py`. It requires three key holders and full-model,
  full-cohort updates. The launcher checks signed-sum bounds against the BFV
  plaintext modulus and rejects selection and sparsification.
- **Post-commit smoke:** a small-vector run fixes the roster before encryption,
  fixes the recovered candidate, and checks five signed projections after
  commit/reveal. Benchmark clients run in process and use X25519 pairwise masks.
- **State machine:** typed records, stage order, canonical serialization,
  signatures, atomic checkpoints, and complete stage-certificate recovery.
  The joint proof backend is unimplemented and the default adapter rejects
  proof checks. The runtime and BFV bridge are separate execution paths.
- **Threshold decryption:** the online Python BFV service reshares the
  n-of-n key generation t-of-n (2-of-3) and decrypts with Lagrange-scaled
  shares for a decryption set `S` fixed in the candidate entry. The separate
  C++ test exercises key recovery with `ShareKeys`/`RecoverSharedKey`.

Processes share a trusted host and Unix account. TNO DKG uses semi-honest
participants and a dishonest-minority assumption. The formal SAMP proof
relations use committed Shamir offsets. See [SECURITY_STATUS.md](SECURITY_STATUS.md)
for the implementation model and [EVIDENCE.md](EVIDENCE.md) for recorded runs.

## Reproduction

From the repository root on Linux with Python 3.12:

```bash
python3.12 -m venv .venv-real
.venv-real/bin/python -m pip install -r real_threshold/requirements.lock
```

Build the t-of-n resharing extension (pybind11 and the OpenFHE install;
peak compiler memory about 1.4 GB):

```text
real_threshold/cpp/build_shamir.sh
```

Run the component and protocol tests:

```text
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-real/bin/python -m pytest -q \
  real_threshold/test_bfv_party_service.py \
  real_threshold/test_bfv_shamir.py \
  real_threshold/test_bfv_service_support.py \
  real_threshold/test_candidate_forgery.py \
  real_threshold/test_contributor_masks.py \
  real_threshold/test_fallback.py \
  real_threshold/test_xof_challenges.py \
  real_threshold/test_protocol.py \
  real_threshold/test_state_machine.py \
  real_threshold/test_state_machine_io.py \
  real_threshold/test_decryption_release_log.py \
  real_threshold/test_g1_round.py \
  real_threshold/test_protocol_regression.py \
  real_threshold/test_state_machine_runtime.py \
  real_threshold/test_tno_paillier_threshold.py \
  real_threshold/test_upload_relation.py \
  real_threshold/test_verification.py
```

Run the three-process BFV service, attack, replay, restart, and integrated
post-commit smoke:

```text
.venv-real/bin/python -m real_threshold.bfv_service_smoke \
  --base-port 41400 \
  --output-dir real_threshold/results/bfv_service_multiprocess_run2
```

Run the end-to-end G1 smoke (state machine, three t-of-n BFV key-holder
processes, four dropout scenarios with timings; the NIZKs are assumed):

```text
.venv-real/bin/python -m real_threshold.g1_bfv_smoke \
  --runs 5 \
  --output-dir real_threshold/results/g1_bfv_smoke_run1
```

To summarize two or more independent launch directories with source hashes:

```text
.venv-real/bin/python -m real_threshold.summarize_hardened_bfv_runs \
  real_threshold/results/bfv_integrated_smoke_v2_run1 \
  real_threshold/results/bfv_integrated_smoke_v2_run2 \
  --repository . \
  --output real_threshold/evidence/bfv_integrated_smoke_summary.json
```

Create the recorded training environment and run the BFV bridge:

```bash
python3.12 -m venv .venv-training
.venv-training/bin/python -m pip install -r real_threshold/requirements-training-bridge.lock
```

```text
.venv-training/bin/python main.py \
  --dataset MNIST --n_clients 4 --epochs 1 --batch-size 15000 \
  --enc True --algorithm bfv --use_threshold True --threshold 3 \
  --real_threshold_services True --quan_bits 16 --quan_alpha 5 \
  --isBatch True --cipher_count True --cuda False \
  --data_dir data_dir --dataset_dir data \
  --log_dir real_threshold/results/legacy_mnist_e2e_run2/logs \
  --real_threshold_run_dir real_threshold/results/legacy_mnist_e2e_run2/runtime \
  --real_threshold_base_port 41500
```

The batch-size-15000 configuration exercises service connectivity. For the recorded one-round training configuration, use `--batch-size 64`. Environment versions are recorded in the two lock files.

The existing Paillier and C++ BFV component commands remain:

```text
.venv-real/bin/python real_threshold/run_paillier_multiprocess.py \
  --parties 4 --corruption-threshold 1 --key-length 3072 \
  --base-port 40200 --drop-player-id 1 \
  --output-dir real_threshold/results/mp_3072_n4_drop1_run1
LD_LIBRARY_PATH=../deps/openfhe-install/lib real_threshold/cpp/build/bfv_threshold_aborts
```

Generated datasets, logs, certificates, private keys, partial decryptions, and participant state live under ignored result/state directories and must never be committed.
