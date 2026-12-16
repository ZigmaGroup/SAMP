# BLS12-381 G1 MSM micro-benchmark

Standalone Rust benchmark of the verifier-side vector commitment evaluation
`prod_{l=1..d} g_l^{x_l}` in BLS12-381 G1 at the CIFAR-100 ResNet-32 dimension
`d = 472,756` (paper Section 5.6, Table 3). It uses arkworks
`G1Projective::msm` (ark-ec 0.5.0, Pippenger with signed digits, `parallel` and
`asm` features). It is independent of the Python code.

Bases are `d` independent random G1 points (seeded ChaCha20). Two scalar
distributions are measured:

- `full`: uniform scalars in F_r (255 bits), the generic case.
- `aggregate`: signed integers `|x| <= k * (2^(b-1) - 1)` with `b = 16`,
  `k = 8`, the range of an aggregate of `k` b-bit quantized updates. A negative
  coordinate is evaluated as `(g^-1)^|x|`; the base negation is inside the
  timed region. Encoding negative values as `q - |x|` instead would cost the
  same as `full`.

Each configuration checks the MSM against naive scalar multiplication on the
first 1,024 terms and checks every timed run against a reference result.
Timing covers only the MSM call (plus the sign handling for `aggregate`);
base and scalar generation are excluded and reported as `setup_seconds`.

## Results

Apple M1 (MacBook Air, 4 performance + 4 efficiency cores, 8 GB RAM),
macOS 14.4.1, rustc 1.100.1, `--release` with fat LTO. Mean ± sample standard
deviation of the timed runs after warm-up.

| Scalars | Threads | Runs | Mean ± std (s) | Median (s) | Min–max (s) |
|---|---|---|---|---|---|
| full 255-bit | 8 | 20 | 2.188 ± 0.033 | 2.183 | 2.127–2.245 |
| full 255-bit | 1 | 10 | 6.788 ± 0.097 | 6.779 | 6.632–6.979 |
| aggregate (\|x\| < 2^18) | 8 | 20 | 0.558 ± 0.013 | 0.558 | 0.544–0.588 |
| aggregate (\|x\| < 2^18) | 1 | 10 | 0.893 ± 0.010 | 0.895 | 0.874–0.908 |

Peak resident memory was below 370 MB per run. Raw per-run times are in
`evidence/`.

arkworks parallelizes across Pippenger windows only, so the 8-thread speedup
is limited (3.1x for `full`, 1.6x for `aggregate`, where most windows are
empty).

## One client's input commitment (`client_commit`)

`src/bin/client_commit.rs` measures one client's commitment
`D^x_i = g_0^omega prod_l g_l^{x_l}` with the prototype's own generators:
the d + 1 points of `real_threshold.bls12_381.input_pedersen(d)`
(try-and-increment SHA-512, cofactor cleared), x_l uniform in the 16-bit
input range `[-32767, 32767]`, omega uniform in F_r. The timed region is the
signed MSM over x (negative coordinates moved onto `-g_l`, negation timed)
plus `g_0^omega`; every run is checked against a generic MSM reference.
Generator derivation is one-time setup per (epoch, d) and is reported
separately as `generator_seconds`.

`check_client_commit.py` runs `client_commit --vector` at d = 1, 2, 17, 300
and checks that the generators (SHA-256 over their compressed encodings) and
the commitment are byte-identical to the Python prototype (cargo and the
binary from this directory, the Python check from the repository root):

```bash
cargo build --release
(cd ../.. && python benchmarks/msm_bls12_381/check_client_commit.py \
  --binary benchmarks/msm_bls12_381/target/release/client_commit --output check.json)
RAYON_NUM_THREADS=1 ./target/release/client_commit --d 472756 --reps 10 --warmup 3
```

Options: `--d` (472756), `--bits` (16), `--reps`, `--warmup`, `--seed`,
`--vector`. The paper's numbers come from the server rerun
(`scripts/paper_rerun_server.py`, stage `commit`).

## Reproduction

```bash
cargo build --release
for s in full aggregate; do
  RAYON_NUM_THREADS=8 ./target/release/samp-msm-bls12-381 --scalars $s --reps 20 --warmup 5
  RAYON_NUM_THREADS=1 ./target/release/samp-msm-bls12-381 --scalars $s --reps 10 --warmup 3
done
```

Options: `--d` (default 472756), `--reps`, `--warmup`, `--scalars full|aggregate`,
`--bits` (16), `--clients` (8), `--seed`. Output is one JSON object on stdout
with the CPU model, thread count, and every run time.
