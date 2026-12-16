# Experiment-server environment for the paper rerun

What `scripts/paper_rerun_server.py` needs on the server, and how to build
it. The layout mirrors the development machine: one parent directory
`<code>` holding the repository and its sibling environments.

```text
<code>/SAMP-main          repository (this tree)
<code>/.venv-training     FL training env: Fig. 2-4, Tab. 5, attacks, tag check
<code>/.venv-real         threshold env: OpenFHE, TNO, aiohttp; G1 smoke, regression
<code>/deps/openfhe-*     OpenFHE source, build, and install (for the C++ helper)
~/.cargo/bin/cargo        Rust toolchain for the MSM benchmark
<data>                    torchvision datasets (MNIST, CIFAR-10, CIFAR-100)
```

`real_threshold/cpp/build_shamir.sh` assumes this layout by default (it
resolves `<code>` as three levels above `real_threshold/cpp`).

## Moving the code

Transfer by git (`git bundle create samp.bundle HEAD` and clone it on
the server, or push to a remote). Do not copy the working directory: the
ignored `real_threshold/cpp/build/` and `benchmarks/msm_bls12_381/target/`
hold macOS binaries and a macOS CMake cache. The runner refuses a dirty
tree and records the commit in every `success.json`.

## Machine

The previous paper runs used Ubuntu 24.04 LTS, an Intel Xeon Gold 6538Y+ (32
cores), and 62 GB RAM, CPU only. The same host keeps the numbers comparable.
Jobs run one at a time; keep the host otherwise idle and record that it was.

- **Memory.** The G1 smoke at d = 472,756 holds 174 MB of Pedersen
  generators and sends each holder a round state of about 0.27 GB
  (hex-encoded; 58 ciphertexts of 394 KB per client, 6 clients), so expect
  a few GB at peak across the coordinator and three holders (estimated, not
  measured at this size). Do not run the CIFAR-100 G1 job on an 8 GB laptop.
  Fig. 4 at n >= 128 uses 30 worker processes.
- **Disk.** Each holder caches its partial decryptions (about 23 MB per
  release at d = 472,756, about 2-3 releases per round, 20 rounds); FL jobs
  write checkpoints. A few tens of GB free is ample.
- **Ports.** G1 holders listen on 127.0.0.1:44400-44402, 44410-44412,
  44420-44422 (one block per model); the BFV bridge uses 44500-44506, the
  Paillier DKG 44600-44603.
- **Time** (estimates for planning, not measurements). G1: Pedersen
  generators about 2, 11, and 19 min for MNIST, CIFAR-10, CIFAR-100, then
  roughly 1-2, 6-9, and 12-15 min per round for 20 rounds each, extrapolated
  from a d = 300 run on the M1. Paillier DKG at 3072 bits: about 2.4 h (the
  manuscript's run took 8549 s). FL stages: hours per CIFAR-100 job (the old
  50-round CIFAR-100 SAMP-Paillier run spent about 53 s per round in
  encryption and aggregation alone). Run under `tmux` or `nohup`; the runner
  resumes from the first job without `success.json`.

## System packages (Ubuntu 24.04)

```bash
sudo apt install build-essential cmake ninja-build git \
    python3.12 python3.12-venv python3.12-dev
```

CMake >= 3.20 (24.04 ships 3.28). OpenMP is not needed (OpenFHE is built
without it, below).

## `.venv-training`

The FL simulation, `paper_scalability.py`, `attack_experiments.py`, and
`bench_tag_check_s9.py` (`torch`, `torchvision`, `tenseal`, `gmpy2`,
`numpy`, `pandas`, `scikit-learn`, `cryptography`). The previous server
runs used the existing training environment; `real_threshold/
requirements-training-bridge.lock` records its pins (`torch==2.13.0+cpu`,
`tenSEAL==0.3.17`, `cryptography==50.0.0`). Reuse that environment if it
is still there, so Fig. 3 and Tab. 5 stay comparable with the earlier runs;
otherwise:

```bash
python3.12 -m venv <code>/.venv-training
<code>/.venv-training/bin/pip install torch==2.13.0 torchvision \
    --index-url https://download.pytorch.org/whl/cpu
<code>/.venv-training/bin/pip install tenseal==0.3.17 gmpy2 numpy pandas \
    scikit-learn cryptography==50.0.0
```

(`torchvision` must be the release paired with `torch 2.13`.) The runner
saves `pip freeze` of every environment into `<root>`.

## The Sec. 6.4 BFV bridge interpreter

Job `threshold/bfv_bridge_mnist_n4` runs `main.py --real_threshold_services
True`: the FL processes (torch, tenseal) and the three key-holder services
(OpenFHE, aiohttp, the `samp_bfv_shamir` extension) start from one
interpreter. Neither environment above has all of these, and the extension
must load the same OpenFHE as the `openfhe` module, so add the training
packages to `.venv-real` after step 4 below:

```bash
<code>/.venv-real/bin/pip install torch==2.13.0 torchvision \
    --index-url https://download.pytorch.org/whl/cpu
<code>/.venv-real/bin/pip install tenseal==0.3.17 numpy pandas scikit-learn
```

`--bridge-python` defaults to `--real-python`; pass another interpreter if
you build a separate environment with the same OpenFHE and extension. Check
with `--check-env --stage threshold`.

## `.venv-real`, OpenFHE, and the C++ helper

The G1 smoke needs the `samp_bfv_shamir` extension (t-of-n resharing and
Lagrange scaling), which compiles against OpenFHE headers and must load the
same OpenFHE library as the `openfhe` Python module. The development machine
builds both from source at the pinned commits; do the same on the server.

1. Python packages:

   ```bash
   python3.12 -m venv <code>/.venv-real
   <code>/.venv-real/bin/pip install -r real_threshold/requirements.lock pybind11==3.1.0
   ```

   The lock pins `openfhe==1.5.1.0.24.4` (the PyPI wheel). Step 3 replaces
   it with a source build of the same version.

2. OpenFHE v1.5.1 (commit `1306d14f8c26bb6150d3e6ad54f28dfe1007689e`),
   configured as on the development machine:

   ```bash
   cd <code>/deps
   git clone https://github.com/openfheorg/openfhe-development
   git -C openfhe-development checkout 1306d14f8c26bb6150d3e6ad54f28dfe1007689e
   cmake -S openfhe-development -B openfhe-build -G Ninja \
       -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=<code>/deps/openfhe-install \
       -DWITH_OPENMP=OFF -DWITH_NATIVEOPT=OFF -DBUILD_UNITTESTS=OFF \
       -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXTRAS=OFF
   cmake --build openfhe-build -j 8 && cmake --install openfhe-build
   ```

   `NATIVE_SIZE` stays at its default, 64. `WITH_OPENMP=OFF` matches the
   development build and the recorded G1 evidence; the PyPI wheel may use
   other options, which is why it is replaced.

3. openfhe-python v1.5.1.0 (commit
   `4f13e2c3a7e35f73f4816904dabd3a3db47b6e51`) against that install:

   ```bash
   git clone https://github.com/openfheorg/openfhe-python
   git -C openfhe-python checkout 4f13e2c3a7e35f73f4816904dabd3a3db47b6e51
   <code>/.venv-real/bin/pip uninstall -y openfhe
   PYBIND=$(<code>/.venv-real/bin/python -c "import pybind11; print(pybind11.get_cmake_dir())")
   cmake -S openfhe-python -B openfhe-python-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_PREFIX_PATH="<code>/deps/openfhe-install;$PYBIND" \
       -DPython_EXECUTABLE=<code>/.venv-real/bin/python
   cmake --build openfhe-python-build -j 8
   ```

   then install the module into `.venv-real` as the openfhe-python README
   describes for a source build (the development machine installed it with
   uv as package `openfhe 1.5.1.0.24.4`). Check that
   `<code>/.venv-real/bin/python -c "import openfhe"` works and that
   `ldd` on the module's `.so` resolves `libOPENFHEpke` to
   `<code>/deps/openfhe-install/lib` (or to the copy inside the package).

4. The C++ helper (pybind11; peak compiler memory about 1.4 GB, `-j1`):

   ```bash
   cd <code>/SAMP-main
   sh real_threshold/cpp/build_shamir.sh <code>/.venv-real/bin/python "$(command -v cmake)" \
       <code>/deps/openfhe-install
   ```

   It writes `real_threshold/cpp/build/samp_bfv_shamir.cpython-312-*.so`
   with an RPATH to the `openfhe` package's `lib/` and the OpenFHE install,
   so one process loads one copy of OpenFHE. `SAMP_BFV_SHAMIR_DIR` overrides
   where `real_threshold/bfv_shamir.py` looks for it.

5. Check before any experiment (tests, not measurements):

   ```bash
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <code>/.venv-real/bin/python -m pytest -q \
       -p no:cacheprovider real_threshold/test_bfv_shamir.py \
       real_threshold/test_bfv_party_service.py real_threshold/test_g1_round.py
   <code>/.venv-real/bin/python -m real_threshold.g1_bfv_smoke --runs 1 \
       --output-dir /tmp/g1-check
   ```

   The full list from `real_threshold/README.md` takes under a minute.

## Rust (MSM)

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    --default-toolchain 1.100.1
```

The runner's `msm/build` and `commit/build` jobs run `cargo build --release
--locked` in `benchmarks/msm_bls12_381` (fat LTO; builds both binaries,
`samp-msm-bls12-381` and `client_commit`; the crates, `sha2` included, come
from crates.io, so the first build needs network access or a vendored
registry). The development machine used rustc 1.100.1.

## Datasets

`main.py --dataset_dir <data>` uses torchvision's MNIST, CIFAR10, and
CIFAR100 with `download=True`; place them under `<data>` in advance if the
server has no internet access. The scalability, attack, tag-check, MSM, and
G1 jobs use synthetic tensors and need no dataset.

## Final check and run

```bash
cd <code>/SAMP-main
python3 scripts/paper_rerun_server.py --output-root <root> --dataset-dir <data> \
    --cargo ~/.cargo/bin/cargo --check-env     # imports, helper, cargo, data
python3 scripts/paper_rerun_server.py --output-root <root> --dataset-dir <data> \
    --cargo ~/.cargo/bin/cargo --dry-run       # the 48 commands
nohup python3 scripts/paper_rerun_server.py --output-root <root> --dataset-dir <data> \
    --cargo ~/.cargo/bin/cargo > <root>.log 2>&1 &
```

`--training-python` and `--real-python` default to `<code>/.venv-training`
and `<code>/.venv-real`. The runner records `lscpu`, `free -g`, rustc, both
`pip freeze` lists, and the commit in `<root>/environment.json`.
