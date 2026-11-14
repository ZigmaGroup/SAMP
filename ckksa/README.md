# CKKSA: CKKS-based encrypted asynchronous SGD

Clients pull encrypted model partitions, decrypt them, compute local updates,
and upload encrypted update partitions. The parameter server applies each
received update using ciphertext addition. Client updates are asynchronous.

`MockCKKSA` uses identity encryption for checking the training flow.
`RealCKKSA` uses TenSEAL CKKS with a default polynomial modulus degree of 8192,
coefficient modulus sizes `[60, 40, 40, 60]`, and scale `2^40`.
The experiment initializes a shared client encryption context and a public
server context. Clients share the CKKS key pair; the server operates on
encrypted partitions under an honest-but-curious model.

## Run

From the repository root:

```bash
python -m ckksa.main --dataset MNIST --n-clients 4 --steps 50 --num-partitions 4 --mock
python -m ckksa.main --dataset MNIST --n-clients 4 --steps 50 --num-partitions 4
```

Add `--cuda` for GPU execution. `--batch-size`, `--lr`, `--seed`, and
`--log-interval` control training; `--poly-modulus-degree` configures CKKS.
Asynchronous scheduling and CKKS approximation affect numerical trajectories.

## Files

| File | Role |
|---|---|
| `main.py` | Experiment entry point and initialization |
| `encryption_interface.py` | Identity and CKKS encryption adapters |
| `parameter_server.py` | Encrypted model and update application |
| `async_client.py` | Client training loop |
| `model_partition.py` | Model partitioning and reconstruction |
