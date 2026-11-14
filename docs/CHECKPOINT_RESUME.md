# Checkpoint and resume

Training supports round-boundary checkpoints for safe pause and resume. A
checkpoint is committed only after every client has updated its global model,
saved its model and Adam optimizer state, and reported its round result.

## Start a checkpointed run

```powershell
.\venv\Scripts\python.exe main.py `
  --dataset CIFAR10 `
  --n_clients 8 `
  --epochs 50 `
  --enc True `
  --algorithm ckks `
  --use_threshold False `
  --cuda False `
  --checkpoint_dir checkpoints\CIFAR10_CKKS
```

The process writes `server.pt` plus one client file per participant. Client
files are epoch-specific, so an interruption halfway through a round cannot
overwrite the previous complete set. The current and previous committed client
sets are retained; older sets are removed after a successful server commit.

## Resume

Use the same experiment parameters and retain or increase total `--epochs`:

```powershell
.\venv\Scripts\python.exe main.py `
  --dataset CIFAR10 `
  --n_clients 8 `
  --epochs 50 `
  --enc True `
  --algorithm ckks `
  --use_threshold False `
  --cuda False `
  --checkpoint_dir checkpoints\CIFAR10_CKKS `
  --resume auto
```

`--resume auto` resumes when `server.pt` exists and otherwise starts fresh.
The loader rejects mismatched parameters and incomplete client sets. The total
epoch count is intentionally excluded from the signature, so a run can be
extended from (for example) 20 to 50 rounds.

## Saved state

- completed epoch and accumulated metrics;
- every client's model and Adam optimizer state;
- Python, NumPy, PyTorch, and CUDA random-number states;
- participation, ciphertext-size, and elapsed-time histories;
- an experiment signature covering dataset, client count, encryption,
  quantization, partitioning, learning rate, and seed settings.

Resume starts at the round after the latest fully committed round. Work from a
partially completed round is intentionally discarded.
