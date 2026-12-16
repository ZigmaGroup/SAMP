# Projection-check latency

`bench_projection_check.py` times one client's aggregate projection check at
CIFAR-100 scale (d = 472,756, n = 8, t = 3, q_v = 2^31 - 1).

> **Legacy.** Both paths below are historical reproductions. The packed check
> of the paper path is unsound (a multiple of q_v added to a packed sum passes
> it; see `test_packed_tag_forgery.py`) and is no longer used by any FL script.
> The FL simulation now checks the unpacked candidate with the state machine's
> `aggregate_projection_check` (s = 9, XOF challenges derived after the
> candidate is fixed); `bench_tag_check_s9.py` times that flow.

- **Paper path (packed, legacy).** Reproduces the former verifier timer in
  `paper_scalability.py`, which produced the paper's "at most 8.4 ms": per
  projection, relay and reconstruct beta from t Shamir shares, expand r_h with
  `PRG_vector` over the L packed Paillier sums, and compare with the aggregate
  tag. `paper_scalability.py` then ran **one** projection; s = 5 and s = 9 repeat
  the per-projection work with r_h = `PRG_vector(alpha, h, L)`.
- **State-machine path (unpacked, legacy challenges).** The beaconless flow
  with the legacy per-coordinate `HashToField` challenges over the unpacked
  x*, then the inner products. `round_challenges` has since switched to XOF
  expansion; `bench_tag_check_s9.py` times the current flow.

## Results

Apple M1 (MacBook Air), Python 3.12.16, numpy 2.5.5, 2048-bit Paillier,
L = 5,253 packed sums (90 slots each). Mean ± sample std.

| Path | s | Runs | Time |
|---|---|---|---|
| Paper path (packed) | 1 | 20 | 11.01 ± 0.80 ms |
| Paper path (packed) | 5 | 20 | 22.23 ± 0.20 ms |
| Paper path (packed) | 9 | 20 | 36.47 ± 2.92 ms |
| State-machine path, legacy challenges | 5 | 3 | 5,662 ± 245 ms (challenge derivation 5,368 ms) |
| State-machine path, legacy challenges | 9 | 3 | 9,632 ± 818 ms (challenge derivation 9,218 ms) |

Peak resident memory was 217 MB. Raw numbers are in
`evidence/d472756_n8.json`.

## Reproduction

The script needs numpy, cryptography, and gmpy2 (the training environment, or
`pip install numpy cryptography==41.0.7 gmpy2==2.3.1`). From the repository
root:

```bash
python benchmarks/projection_check/bench_projection_check.py \
  --output benchmarks/projection_check/evidence/d472756_n8.json
```

## Current flow at s = 9: `bench_tag_check_s9.py`

Times one client's aggregate tag check in the current state machine, at
d = 472,756 under profile P1 (q_v = 2^31 - 1, s = 9), n = 8, t = 3. The timer
includes seed derivation, XOF challenge expansion for all nine projections,
reduction of x* into Z_q and the inner products, Shamir reconstruction of each
aggregate offset, and the masked-tag comparison. Setup is outside the timer.
Before timing, the script checks that a tampered aggregate is rejected and
that the numpy and pure-Python inner products agree.

Apple M1 (MacBook Air), Python 3.12.16, 2 warm-up runs, then 20 measured runs.
Mean ± sample std:

| Backend | Total | Challenge generation | Inner products | Peak RSS |
|---|---|---|---|---|
| numpy 2.5.5 (`xof_challenge_vector_numpy`) | 90.8 ± 3.4 ms | 43.9 ms | 46.8 ms | 244 MB |
| pure Python (`xof_challenge_vector`) | 751.6 ± 12.0 ms | 348.9 ms | 402.4 ms | 177 MB |

Both backends produce the same challenges: the script checks this before
timing, and `real_threshold/test_xof_challenges.py` compares them element by
element. Raw runs: `evidence/tag_check_s9_m1_numpy.json`,
`evidence/tag_check_s9_m1_python.json`.

To rerun on another machine, use any environment with `cryptography`, plus
numpy for the faster inner product. From the repository root:

```bash
python benchmarks/projection_check/bench_tag_check_s9.py --runs 20 \
  --output benchmarks/projection_check/evidence/tag_check_s9_<host>.json
```

The script prints `mean ± std (n=runs)` and the CPU model, and writes every
run's component times to the JSON. `--backend python` forces the pure-Python
challenges and inner product, and `--projections` / `--modulus` change the profile. The
script refuses parameters with `q_v^s <= 2^255`.
