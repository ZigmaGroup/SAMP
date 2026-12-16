# Experiment commands

Run commands from the repository root with the environment activated.

## Synchronous training

The following options select each training path. Add them to
`python main.py --dataset MNIST --n_clients 8 --epochs 50 --cuda False`.

| Path | Options |
|---|---|
| FedAvg | `--enc False` |
| CKKS | `--enc True --algorithm ckks --use_threshold False` |
| BatchCrypt-style Paillier | `--enc True --algorithm paillier --use_threshold False --isBatch True` |
| BFV | `--enc True --algorithm bfv --use_threshold False` |
| Functional threshold CKKS | `--enc True --algorithm ckks --use_threshold True --threshold 3` |
| Functional SAMP-Paillier | `--enc True --algorithm paillier --use_threshold True --threshold 3 --isBatch True` |
| Functional SAMP-BFV | `--enc True --algorithm bfv --use_threshold True --threshold 3` |

The independent BFV service path is documented in
[real_threshold/README.md](real_threshold/README.md).
Use an explicit `--threshold` to record the intended experiment configuration.

## Asynchronous and masking baselines

```bash
python -m ckksa.main --dataset MNIST --n-clients 4 --steps 50 --num-partitions 4 --mock
python -m ckksa.main --dataset MNIST --n-clients 4 --steps 50 --num-partitions 4
python -m src.bbglr.simulate --n 8 --t 3 --dim 1000 --dropout 2
```

## Scalability and attacks

```bash
python paper_scalability.py --n 8 --runs 5 --output results/paper_scalability.json
python attack_experiments.py --n 8 --trials 5 --model mnist --output results/attack_detection.json
python -m real_threshold.run_protocol_regression
```

The first command measures encryption, ciphertext aggregation, and verification.
The second evaluates SAMP-SA attacks. The third tests signed-manifest release
and projection verification with ideal additive-ciphertext semantics, at P1
(s = 9); `--legacy-s5` reproduces the recorded five-projection run only.

## Export

```bash
python export_results.py --dataset MNIST --algorithm fedavg
python export_results.py --dataset MNIST --algorithm paillier --is-batch
python export_results.py --dataset MNIST --algorithm paillier --use-threshold --is-batch
python export_results.py --dataset MNIST --algorithm bfv --use-threshold
```

Use `--log-file` and `--output-file` to select explicit paths. Export options
must match the training configuration.

## Performance estimates

```bash
python scripts/simulate_perf_table.py --dataset MNIST --U 8 --t 3 --rounds 50   --read_plaintext results/MNIST_FedAvg.xlsx --read_ckks results/MNIST_CKKS.xlsx   --out results/perf_sim_MNIST.xlsx --out_json results/perf_sim_MNIST.json
```

This utility combines recorded training results, component microbenchmarks,
and estimated communication costs. The workbook Notes sheet describes the
sources and estimation rules.
