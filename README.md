# SAMP: Secure Aggregation with Privacy and Verifiability against a Malicious Aggregation Server

This repository contains the experiment source for SAMP: federated-learning
experiments, aggregation and verification benchmarks, attack regressions, and
multiprocess threshold-encryption components.

## Code and results for the paper

The paper uses the code at tag [`tkde-r1.1`](https://github.com/ZigmaGroup/SAMP/tree/tkde-r1.1). The raw records of its server experiments are in two repositories:

- [samp-paper-rerun-20261212](https://github.com/mengjiac2023/samp-paper-rerun-20261212)
- [samp-paper-supplemental-rerun-20261215](https://github.com/mengjiac2023/samp-paper-supplemental-rerun-20261215)

## Repository structure

| Path | Contents |
|---|---|
| `main.py`, `client.py`, `server.py` | Synchronous federated-learning experiments |
| `encryption/` | Encryption, quantization, packing, signatures, and functional threshold interfaces |
| `real_threshold/` | TNO Paillier component, OpenFHE BFV services, release authorization, and abstract protocol state machine |
| `paper_scalability.py` | Client encryption, ciphertext aggregation, and verification benchmarks |
| `attack_experiments.py` | SAMP-SA receipt, inclusion, and aggregation attack experiments |
| `ckksa/` | Asynchronous CKKS baseline |
| `src/bbglr/` | Bonawitz-style masking baseline simulator |
| `scripts/` | Experiment orchestration, summaries, and performance estimates |
| `real_threshold/evidence/` | Recorded results, source hashes, and workload provenance |
| `docs/` | Protocol specifications and experiment documentation |

## Environment

Create an environment for the training and baseline experiments:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy tenseal gmpy2 cryptography scikit-learn pandas openpyxl pytest
```

The tested OpenFHE service environment uses Linux and Python 3.12. Its exact
packages are listed in `real_threshold/requirements.lock`; the FL bridge
environment is recorded in `real_threshold/requirements-training-bridge.lock`.
Setup and commands for these components appear in
[real_threshold/README.md](real_threshold/README.md).

## Training

Run one MNIST round with the plaintext baseline:

```bash
python main.py --dataset MNIST --n_clients 4 --epochs 1   --enc False --cuda False --dataset_dir data --data_dir data_dir --log_dir log
```

Run the functional SAMP-Paillier experiment:

```bash
python main.py --dataset MNIST --n_clients 8 --epochs 50   --enc True --algorithm paillier --use_threshold True --threshold 3   --isBatch True --quan_bits 16 --cuda False   --dataset_dir data --data_dir data_dir --log_dir log
```

`main.py` accepts MNIST, FashionMNIST, CIFAR10, and CIFAR100. Dataset files are
downloaded through torchvision into `--dataset_dir`. Set `--cuda True` for
CUDA execution. [COMMANDS_REFERENCE.md](COMMANDS_REFERENCE.md) lists the
baseline, export, scalability, and attack commands.

## Implementation

The training paths in `encryption/` use centralized setup and functional
threshold interfaces. The Paillier path retains a complete private key and
returns a decrypted value through the share interface; the TenSEAL paths use
secret-key decryption and a response-count check.

`real_threshold/` provides a separate TNO Paillier DKG/decryption component
and a three-process OpenFHE BFV service connected to the FL loop through
`--real_threshold_services True`. Each BFV key holder checks the signed,
quorum-certified full-cohort manifest and recomputes its ciphertext sum before
releasing a partial decryption. The service runs on a trusted host; the Python
BFV path requires all three key holders.

The full SAMP state machine has typed records, stage ordering, signature
adapters, and durable checkpoints. Its upload, aggregate-offset, and tag proofs
use abstract interfaces. The joint cryptographic proof backend is unimplemented;
the default adapter rejects these proof checks. The small-vector BFV smoke
uses X25519 pairwise masks and commit/reveal challenges. The formal protocol
specifies committed Shamir offsets and the joint proof relations described in
[docs/BACKEND_REQUIREMENTS.md](docs/BACKEND_REQUIREMENTS.md).

## Measurements and tests

`paper_scalability.py` measures encryption, ciphertext aggregation, and
verification in separate timers. `scripts/simulate_perf_table.py` combines
existing results, component microbenchmarks, and parameter-based estimates;
its output includes the derivation notes. Recorded run parameters and hashes
are in [real_threshold/EVIDENCE.md](real_threshold/EVIDENCE.md) and
`real_threshold/evidence/`.

Run the protocol and serialization tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q   real_threshold/test_protocol.py real_threshold/test_verification.py   real_threshold/test_upload_relation.py real_threshold/test_state_machine.py   real_threshold/test_state_machine_io.py real_threshold/test_state_machine_runtime.py
```

Training checkpoint instructions are in
[docs/CHECKPOINT_RESUME.md](docs/CHECKPOINT_RESUME.md).
The [documentation index](docs/README.md) links the protocol and experiment references.
