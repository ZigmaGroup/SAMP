import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from utils.checkpoint import (
    load_client_checkpoint,
    prepare_resume,
    save_client_checkpoint,
    save_server_checkpoint,
)


def make_args(checkpoint_dir, n_clients=2):
    return SimpleNamespace(
        dataset="MNIST",
        n_clients=n_clients,
        batch_size=8,
        lr=0.001,
        weighted=False,
        split="iid",
        noniid_method="dirichlet",
        n_shards=5,
        alpha=1,
        enc=True,
        algorithm="ckks",
        use_threshold=False,
        threshold=None,
        isBatch=True,
        enc_batch_size=4096,
        quan_bits=16,
        quan_alpha=5.0,
        isSpars="full",
        topk=0.2,
        seed=42,
        checkpoint_dir=str(checkpoint_dir),
        resume="auto",
    )


class CheckpointResumeTest(unittest.TestCase):
    def test_complete_round_restores_model_optimizer_and_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = make_args(Path(temporary))
            saved_models = []
            saved_optimizers = []

            for rank in range(args.n_clients):
                torch.manual_seed(100 + rank)
                model = torch.nn.Linear(3, 2)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                loss = model(torch.ones(2, 3)).sum()
                loss.backward()
                optimizer.step()
                save_client_checkpoint(args, rank, 4, model, optimizer)
                saved_models.append({k: v.clone() for k, v in model.state_dict().items()})
                saved_optimizers.append(optimizer.state_dict())

            server_model = torch.nn.Linear(3, 2)
            save_server_checkpoint(
                args=args,
                completed_epoch=4,
                model=server_model,
                accuracy_list=[10.0, 20.0, 30.0, 40.0, 50.0],
                loss_list=[5.0, 4.0, 3.0, 2.0, 1.0],
                time_list=[1.0, 2.0, 3.0, 4.0, 5.0],
                participation_list=[5, 5],
                total_ciphertext_size=123,
                cipher_size_list=[20, 21, 22, 23, 24],
                elapsed_time=5.0,
            )

            state = prepare_resume(args)
            self.assertEqual(args.start_epoch, 5)
            self.assertEqual(state["completed_epoch"], 4)

            for rank in range(args.n_clients):
                restored_model = torch.nn.Linear(3, 2)
                restored_optimizer = torch.optim.Adam(
                    restored_model.parameters(), lr=args.lr
                )
                load_client_checkpoint(
                    args, rank, restored_model, restored_optimizer, 4
                )
                for key, value in restored_model.state_dict().items():
                    self.assertTrue(torch.equal(value, saved_models[rank][key]))
                restored_state = restored_optimizer.state_dict()
                self.assertEqual(
                    restored_state["param_groups"],
                    saved_optimizers[rank]["param_groups"],
                )
                self.assertEqual(
                    set(restored_state["state"]),
                    set(saved_optimizers[rank]["state"]),
                )
                for parameter_id, saved_parameter_state in saved_optimizers[rank]["state"].items():
                    restored_parameter_state = restored_state["state"][parameter_id]
                    self.assertEqual(
                        set(restored_parameter_state), set(saved_parameter_state)
                    )
                    for state_name, saved_value in saved_parameter_state.items():
                        restored_value = restored_parameter_state[state_name]
                        if torch.is_tensor(saved_value):
                            self.assertTrue(torch.equal(restored_value, saved_value))
                        else:
                            self.assertEqual(restored_value, saved_value)

    def test_auto_without_checkpoint_starts_fresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = make_args(Path(temporary))
            self.assertIsNone(prepare_resume(args))
            self.assertEqual(args.start_epoch, 0)

    def test_incomplete_round_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = make_args(Path(temporary))
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            save_client_checkpoint(args, 0, 2, model, optimizer)
            save_server_checkpoint(
                args, 2, model, [], [], [], [3, 3], 0, [], 0.0
            )
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete checkpoint"):
                prepare_resume(args)

    def test_old_client_sets_are_removed_after_server_commit(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = make_args(Path(temporary), n_clients=1)
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            for epoch in range(3):
                save_client_checkpoint(args, 0, epoch, model, optimizer)
            save_server_checkpoint(
                args, 2, model, [], [], [], [3], 0, [], 0.0
            )
            root = Path(temporary)
            self.assertFalse((root / 'client_0_epoch_0000.pt').exists())
            self.assertTrue((root / 'client_0_epoch_0001.pt').exists())
            self.assertTrue((root / 'client_0_epoch_0002.pt').exists())

    def test_legacy_integer_encoding_signature_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = make_args(Path(temporary), n_clients=1)
            args.algorithm = 'paillier'
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            client_path = save_client_checkpoint(args, 0, 0, model, optimizer)
            save_server_checkpoint(args, 0, model, [], [], [], [1], 0, [], 0.0)
            payload = torch.load(client_path, map_location='cpu', weights_only=False)
            payload['signature'].pop('integer_encoding_version')
            torch.save(payload, client_path)
            with self.assertRaisesRegex(ValueError, 'Checkpoint parameters do not match'):
                prepare_resume(args)
            return
            self.assertFalse((root / "client_0_epoch_0000.pt").exists())
            self.assertTrue((root / "client_0_epoch_0001.pt").exists())
            self.assertTrue((root / "client_0_epoch_0002.pt").exists())


if __name__ == "__main__":
    unittest.main()
