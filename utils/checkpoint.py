"""Round-boundary checkpoints for resumable federated-learning experiments."""

import os
import random
from pathlib import Path

import numpy as np
import torch
from encryption.quantize import INTEGER_ENCODING_VERSION


CHECKPOINT_VERSION = 1


def checkpoint_enabled(args):
    return bool(getattr(args, "checkpoint_dir", ""))


def checkpoint_dir(args):
    value = getattr(args, "checkpoint_dir", "")
    if not value:
        raise ValueError("checkpoint_dir is required for checkpoint operations")
    return Path(value).resolve()


def experiment_signature(args):
    """Return fields that must match when resuming an experiment."""
    fields = (
        "dataset", "n_clients", "batch_size", "lr", "weighted", "split",
        "noniid_method", "n_shards", "alpha", "enc", "algorithm",
        "use_threshold", "threshold", "isBatch", "enc_batch_size",
        "quan_bits", "quan_alpha", "isSpars", "topk", "seed",
    )
    signature = {name: getattr(args, name, None) for name in fields}
    if getattr(args, 'algorithm', None) in {'paillier', 'bfv'}:
        signature['integer_encoding_version'] = INTEGER_ENCODING_VERSION
    if getattr(args, 'sequential_clients', False):
        signature['execution_mode'] = 'sequential_clients_v1'
        signature['sequential_client_threads'] = getattr(args, 'sequential_client_threads', 4)
    return signature


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _validate_payload(payload, args, role, completed_epoch=None):
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version: {payload.get('version')}"
        )
    if payload.get("role") != role:
        raise ValueError(
            f"Expected a {role} checkpoint, got {payload.get('role')}"
        )
    expected = experiment_signature(args)
    if payload.get("signature") != expected:
        raise ValueError(
            "Checkpoint parameters do not match the current experiment. "
            f"expected={expected}, saved={payload.get('signature')}"
        )
    if completed_epoch is not None and payload.get("completed_epoch") != completed_epoch:
        raise ValueError(
            f"Checkpoint epoch mismatch: expected {completed_epoch}, "
            f"got {payload.get('completed_epoch')}"
        )


def client_checkpoint_path(args, rank, completed_epoch):
    return checkpoint_dir(args) / (
        f"client_{rank}_epoch_{completed_epoch:04d}.pt"
    )


def server_checkpoint_path(args):
    return checkpoint_dir(args) / "server.pt"


def cleanup_client_checkpoints(args, completed_epoch, keep_epochs=2):
    """Keep the current and previous committed client checkpoint sets."""
    if not checkpoint_enabled(args):
        return
    oldest_to_keep = max(0, completed_epoch - keep_epochs + 1)
    root = checkpoint_dir(args)
    for path in root.glob("client_*_epoch_*.pt"):
        try:
            epoch = int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if epoch < oldest_to_keep:
            try:
                path.unlink()
            except OSError:
                # Cleanup is best-effort and must not invalidate a committed
                # checkpoint or stop an otherwise healthy experiment.
                pass


def save_client_checkpoint(args, rank, completed_epoch, model, optimizer, rng_state=None):
    if not checkpoint_enabled(args):
        return None
    payload = {
        "version": CHECKPOINT_VERSION,
        "role": "client",
        "rank": rank,
        "completed_epoch": completed_epoch,
        "signature": experiment_signature(args),
        "model_state": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "optimizer_state": optimizer.state_dict(),
        "rng_state": _rng_state() if rng_state is None else rng_state,
    }
    path = client_checkpoint_path(args, rank, completed_epoch)
    _atomic_torch_save(payload, path)
    return path


def load_client_checkpoint(args, rank, model, optimizer, completed_epoch):
    path = client_checkpoint_path(args, rank, completed_epoch)
    if not path.exists():
        raise FileNotFoundError(f"Missing client checkpoint: {path}")
    payload = _torch_load(path)
    _validate_payload(payload, args, "client", completed_epoch)
    if payload.get("rank") != rank:
        raise ValueError(
            f"Client checkpoint rank mismatch: expected {rank}, "
            f"got {payload.get('rank')}"
        )
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    device = next(model.parameters()).device
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    _restore_rng_state(payload.get("rng_state"))
    return payload


def save_server_checkpoint(
    args,
    completed_epoch,
    model,
    accuracy_list,
    loss_list,
    time_list,
    participation_list,
    total_ciphertext_size,
    cipher_size_list,
    elapsed_time,
):
    if not checkpoint_enabled(args):
        return None
    payload = {
        "version": CHECKPOINT_VERSION,
        "role": "server",
        "completed_epoch": completed_epoch,
        "signature": experiment_signature(args),
        "global_model_state": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "accuracy_list": list(accuracy_list),
        "loss_list": list(loss_list),
        "time_list": list(time_list),
        "participation_list": list(participation_list),
        "total_ciphertext_size": total_ciphertext_size,
        "cipher_size_list": list(cipher_size_list),
        "elapsed_time": elapsed_time,
        "rng_state": _rng_state(),
    }
    path = server_checkpoint_path(args)
    _atomic_torch_save(payload, path)
    cleanup_client_checkpoints(args, completed_epoch)
    return path


def load_server_checkpoint(args):
    path = server_checkpoint_path(args)
    if not path.exists():
        raise FileNotFoundError(f"Missing server checkpoint: {path}")
    payload = _torch_load(path)
    _validate_payload(payload, args, "server")
    return payload


def prepare_resume(args):
    """Validate a complete checkpoint set and assign args.start_epoch."""
    args.start_epoch = 0
    resume = getattr(args, "resume", None)
    if not resume:
        return None
    if not checkpoint_enabled(args):
        raise ValueError("--resume requires --checkpoint_dir")

    server_path = server_checkpoint_path(args)
    if not server_path.exists():
        if str(resume).lower() == "auto":
            return None
        raise FileNotFoundError(f"Resume checkpoint not found: {server_path}")

    server_state = load_server_checkpoint(args)
    completed_epoch = int(server_state["completed_epoch"])
    for rank in range(args.n_clients):
        path = client_checkpoint_path(args, rank, completed_epoch)
        if not path.exists():
            raise FileNotFoundError(
                f"Incomplete checkpoint set for epoch {completed_epoch}: {path}"
            )
        payload = _torch_load(path)
        _validate_payload(payload, args, "client", completed_epoch)
        if payload.get("rank") != rank:
            raise ValueError(f"Invalid client rank in checkpoint: {path}")

    args.start_epoch = completed_epoch + 1
    return server_state


def restore_server_state(args, model):
    if getattr(args, "start_epoch", 0) == 0:
        return None
    payload = load_server_checkpoint(args)
    # In standard encrypted modes, clients own the decrypted global model.
    # For plaintext and threshold modes, the server model is authoritative.
    if not args.enc or getattr(args, "use_threshold", False):
        model.load_state_dict(payload["global_model_state"])
    _restore_rng_state(payload.get("rng_state"))
    return payload
