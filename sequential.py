"""Low-resident-memory, round-by-round sequential client execution."""

import gc
import csv
import os
import pickle
import shutil
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.optim as optim
import tenseal as ts

from client import enc_params, params_tolist, params_tomodel, test_epoch, train_epoch
from encryption import samp_utils, samp_verify
from real_threshold.protocol import ProtocolViolation
from encryption.bfv import bfv_dec, bfv_enc
from encryption.paillier import PaillierCipher, paillier_dec, paillier_enc
from encryption.quantize import quantization_diagnostics, quantize_signed
from utils.checkpoint import (
    load_client_checkpoint,
    restore_server_state,
    save_client_checkpoint,
    save_server_checkpoint,
)
from utils.util import logging, model_init


PHASE_FIELDS = [
    'run_id', 'epoch', 'dataset', 'n_clients', 'threshold', 'scheme',
    'execution_mode', 'client_threads', 'seed', 'split', 'batch_size',
    'learning_rate', 'device', 'quan_bits', 'quan_alpha',
    'enc_batch_size', 'combine_mode', 'setup_seconds',
    'partial_decrypt_mode', 'verification_mode',
    'local_train_sum_seconds', 'local_train_max_seconds',
    'client_encode_sum_seconds', 'client_encode_max_seconds',
    'client_encrypt_sum_seconds', 'client_encrypt_max_seconds',
    'client_proof_sum_seconds', 'client_proof_max_seconds',
    'client_serialize_sum_seconds', 'client_serialize_max_seconds',
    'client_crypto_sum_seconds', 'client_crypto_max_seconds',
    'uplink_bytes', 'server_homomorphic_aggregate_seconds',
    'partial_decrypt_seconds', 'server_decrypt_or_combine_seconds',
    'verification_seconds', 'decode_seconds', 'model_update_seconds',
    'evaluation_seconds', 'checkpoint_seconds', 'paper_agg_time_seconds',
    'online_compute_seconds', 'online_protocol_seconds', 'network_seconds',
    'round_wall_seconds',
    'quant_total_values', 'quant_clipped_values', 'quant_clipped_fraction',
    'quant_max_abs_input', 'quant_effective_alpha', 'quant_max_abs_over_alpha',
    'quantization_step', 'quantization_mae', 'quantization_rmse',
    'accuracy', 'loss',
    # Appended (post-candidate tags) so files with the old header stay aligned.
    'client_tag_sum_seconds', 'client_tag_max_seconds', 'projections',
    # Appended: the slowest roster member's sum of offset shares.
    'member_offset_sum_max_seconds',
]


def _scheme_name(args):
    if not args.enc:
        return 'FedAvg'
    if args.algorithm == 'paillier':
        return 'SAMP' if args.use_threshold else 'BatchCrypt'
    if args.algorithm == 'bfv':
        return 'T-BFV' if args.use_threshold else 'BFV'
    return args.algorithm.upper()


def _runs_samp_check(args):
    """SAMP-Paillier and SAMP-BFV both run the s = 9 check in this simulation."""
    return bool(args.enc and args.use_threshold and args.algorithm in ('paillier', 'bfv'))


def _append_phase_csv(args, row):
    path = Path(args.log_dir) / ('{}_phase_timing.csv'.format(_scheme_name(args).replace('-', '_')))
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=PHASE_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, '') for name in PHASE_FIELDS})


def _cpu_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _floating_state_values(model, weight):
    """Flatten only floating model state that is applied after aggregation."""
    arrays = [
        value.detach().cpu().reshape(-1).numpy()
        for value in model.state_dict().values()
        if value.is_floating_point()
    ]
    if not arrays:
        return np.array([], dtype=np.float64)
    return np.concatenate(arrays).astype(np.float64, copy=False) * weight


def _client_round_worker(
    rank,
    epoch,
    args,
    device,
    dataset,
    kwargs,
    train_weight,
    global_state_path,
    upload_path,
    crypto_config,
):
    """Train and encrypt exactly one client round, then exit."""
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    model = model_init(args.dataset, device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    if epoch > 0:
        load_client_checkpoint(args, rank, model, optimizer, epoch - 1)
    global_state = torch.load(global_state_path, map_location=device, weights_only=False)
    model.load_state_dict(global_state)

    loader = torch.utils.data.DataLoader(dataset, **kwargs)
    train_begin = time.perf_counter()
    train_epoch(epoch, args, model, device, loader, optimizer, rank)
    train_time = time.perf_counter() - train_begin
    params, _, _ = params_tolist(model)
    diagnostic_values = None
    if (
        getattr(args, 'quant_diagnostics', False)
        and args.enc
        and args.algorithm in ('paillier', 'bfv')
    ):
        diagnostic_values = _floating_state_values(model, train_weight)

    upload = {
        'rank': rank,
        'train_time': train_time,
        'optimizer_state': optimizer.state_dict(),
        'rng_state': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
        },
    }
    if not args.enc:
        upload['payload'] = params
    elif args.algorithm == 'paillier':
        cipher = PaillierCipher()
        cipher.set_public_key(crypto_config['paillier_public_key'])
        weighted = (np.asarray(params) * train_weight).tolist()
        if diagnostic_values is not None:
            upload['quantization_diagnostics'] = quantization_diagnostics(
                diagnostic_values,
                args.quan_bits,
                alpha=args.quan_alpha,
                aggregation_weight=args.quant_weight_scale,
            )
        if args.use_threshold:
            encode_begin = time.perf_counter()
            packed, quan_list, slot_bits, batch_size = samp_utils.samp_pack_params(weighted, cipher, args)
            upload['encode_time'] = time.perf_counter() - encode_begin
            encrypt_begin = time.perf_counter()
            upload['payload'] = samp_utils.samp_encrypt_packed(packed, cipher)
            upload['encryption_time'] = time.perf_counter() - encrypt_begin
            upload['slot_bits'] = slot_bits
            upload['packed_batch_size'] = batch_size
            _attach_offset_shares(
                upload, args, samp_utils.samp_client_input(quan_list, args.quan_bits),
                upload_path, rank,
            )
        else:
            upload['payload'], timing = paillier_enc(weighted, cipher, args, return_timing=True)
            upload['encode_time'] = timing['encode_seconds']
            upload['encryption_time'] = timing['encrypt_seconds']
    elif args.algorithm in ('bfv', 'ckks'):
        if args.algorithm == 'bfv':
            params = (np.asarray(params) * train_weight).tolist()
            if diagnostic_values is not None:
                upload['quantization_diagnostics'] = quantization_diagnostics(
                    diagnostic_values,
                    args.quan_bits,
                    alpha=args.quan_alpha,
                    aggregation_weight=args.quant_weight_scale,
                )
        if args.algorithm == 'bfv':
            with open(os.path.join(args.data_dir, 'bfv_ctx'), 'rb') as handle:
                context = ts.context_from(handle.read())
            # x_i before bfv_enc pads params in place.
            own_input = _bfv_client_input(params, args) if args.use_threshold else None
            upload['payload'], timing = bfv_enc(params, context, args, return_timing=True)
            upload['encode_time'] = timing['encode_seconds']
            upload['encryption_time'] = timing['encrypt_seconds']
            if args.use_threshold:
                _attach_offset_shares(upload, args, own_input, upload_path, rank)
        else:
            enc_begin = time.perf_counter()
            upload['payload'] = enc_params(params, {}, args, epoch=epoch)
            upload['encode_time'] = 0.0
            upload['encryption_time'] = time.perf_counter() - enc_begin
    else:
        raise ValueError('Unsupported sequential encryption algorithm: {}'.format(args.algorithm))

    protocol_message = {
        key: value for key, value in upload.items()
        if key not in {
            'train_time', 'optimizer_state', 'rng_state', 'encode_time',
            'encryption_time', 'proof_time', 'serialize_time',
            'quantization_diagnostics',
        }
    }
    serialize_begin = time.perf_counter()
    upload['uplink_bytes'] = len(pickle.dumps(protocol_message, protocol=pickle.HIGHEST_PROTOCOL))
    upload['serialize_time'] = time.perf_counter() - serialize_begin
    torch.save(upload, upload_path)


def _client_secret_path(upload_path, rank):
    return Path(upload_path).parent / ('client_secret_{}.pt'.format(rank))


def _bfv_client_input(params, args):
    """A SAMP-BFV client's signed quantized input x_i (the BFV slot values)."""
    return [
        int(value) for value in quantize_signed(
            params, args.quan_bits, alpha=args.quan_alpha,
            aggregation_weight=args.quant_weight_scale,
        )
    ]


def _attach_offset_shares(upload, args, own_input, upload_path, rank):
    """Upload Shamir shares of 9 offsets; no tag before the candidate.

    The same step for SAMP-Paillier and SAMP-BFV. The offsets and x_i stay
    in the client's private state for the post-candidate tag step.
    """
    proof_begin = time.perf_counter()
    offsets = samp_verify.new_offsets()
    upload['offset_shares'] = samp_verify.share_offsets(
        offsets, args.threshold, args.n_clients
    )
    upload['proof_time'] = time.perf_counter() - proof_begin
    torch.save(
        {'own_input': own_input, 'offsets': offsets},
        _client_secret_path(upload_path, rank),
    )


def _round_clients_worker(
    epoch,
    args,
    device,
    datasets,
    kwargs,
    train_weights,
    global_state_path,
    spool_path,
    crypto_config,
):
    """Process every client serially inside one short-lived runtime."""
    torch.set_num_threads(getattr(args, 'sequential_client_threads', 4))
    torch.set_num_interop_threads(1)
    for rank, dataset in enumerate(datasets):
        upload_path = Path(spool_path) / ('upload_{}.pt'.format(rank))
        _client_round_worker(
            rank, epoch, args, device, dataset, kwargs, train_weights[rank],
            global_state_path, str(upload_path), crypto_config,
        )
        gc.collect()


class _IncrementalAggregator:
    def __init__(self, args, kwargs_IPC, total_params, train_weights, epoch):
        self.args = args
        self.kwargs_IPC = kwargs_IPC
        self.total_params = total_params
        self.train_weights = train_weights
        self.epoch = epoch
        self.value = None
        self.slot_bits = None
        self.packed_batch_size = None
        self.uplink_bytes = 0
        self.contributors = []
        self.summed_offset_shares = {}
        self.member_offset_sum_seconds = {}  # holder -> its share sums, all uploads
        self.client_tag_seconds = []
        self.spool = None
        self.homomorphic_aggregate_seconds = 0.0
        self.decrypt_or_combine_seconds = 0.0
        self.decode_seconds = 0.0
        self.verification_seconds = 0.0
        self.combine_mode = 'none'

        self.paillier = None
        self.mod = None
        self.context = None
        if args.enc and args.algorithm == 'paillier':
            self.paillier = kwargs_IPC['enc_tools']['cls_paillier']
            self.mod = self.paillier.get_n() ** 2
        elif args.enc and args.algorithm in ('bfv', 'ckks'):
            name = 'bfv_ctx' if args.algorithm == 'bfv' else 'context_params'
            with open(os.path.join(args.data_dir, name), 'rb') as handle:
                self.context = ts.context_from(handle.read())

    def add(self, upload):
        aggregate_start = time.perf_counter()
        rank = upload['rank']
        payload = upload['payload']
        self.uplink_bytes += int(upload.get('uplink_bytes', 0))
        if not self.args.enc:
            weighted = np.asarray(payload, dtype=np.float64) * self.train_weights[rank]
            self.value = weighted if self.value is None else self.value + weighted
            self.homomorphic_aggregate_seconds += time.perf_counter() - aggregate_start
            return
        if self.args.algorithm == 'paillier':
            if self.args.use_threshold:
                self.slot_bits = upload['slot_bits']
                self.packed_batch_size = upload['packed_batch_size']
                self._add_offset_shares(rank, upload)
            if self.value is None:
                self.value = list(payload)
            else:
                if len(self.value) != len(payload):
                    raise ValueError('Sequential Paillier ciphertext batch count mismatch')
                self.value = [
                    (left * right) % self.mod for left, right in zip(self.value, payload)
                ]
            self.homomorphic_aggregate_seconds += time.perf_counter() - aggregate_start
            return
        if self.args.algorithm == 'bfv':
            if self.args.use_threshold:
                self._add_offset_shares(rank, upload)
            if self.value is None:
                self.value = list(payload)
            else:
                if len(self.value) != len(payload):
                    raise ValueError('Sequential BFV ciphertext batch count mismatch')
                for index, serialized in enumerate(payload):
                    current = ts.BFVVector.load(self.context, self.value[index])
                    current += ts.BFVVector.load(self.context, serialized)
                    self.value[index] = current.serialize()
            self.homomorphic_aggregate_seconds += time.perf_counter() - aggregate_start
            return
        if self.args.algorithm == 'ckks':
            weight = self.train_weights[rank]
            if self.value is None:
                self.value = [
                    (ts.CKKSVector.load(self.context, item) * weight).serialize()
                    for item in payload
                ]
            else:
                if len(self.value) != len(payload):
                    raise ValueError('Sequential CKKS ciphertext batch count mismatch')
                for index, serialized in enumerate(payload):
                    current = ts.CKKSVector.load(self.context, self.value[index])
                    current += ts.CKKSVector.load(self.context, serialized) * weight
                    self.value[index] = current.serialize()
            self.homomorphic_aggregate_seconds += time.perf_counter() - aggregate_start

    def _add_offset_shares(self, rank, upload):
        self.contributors.append(rank)
        for holder, share in upload['offset_shares'].items():
            # Roster member `holder` adds this client's share to its sum.
            sum_start = time.perf_counter()
            previous = self.summed_offset_shares.get(holder)
            self.summed_offset_shares[holder] = (
                tuple(share) if previous is None
                else samp_verify.sum_vectors([previous, share])
            )
            self.member_offset_sum_seconds[holder] = (
                self.member_offset_sum_seconds.get(holder, 0.0)
                + time.perf_counter() - sum_start
            )

    def _verify_candidate(self, candidate):
        """Post-candidate tags and the s = 9 check; shared by both SAMP schemes."""
        # Post-candidate client step: each client reads only its own
        # private state and answers 9 tags over its own input.
        setup_secret = self.kwargs_IPC['threshold_setup']['alpha']
        seed = samp_verify.challenge_seed(setup_secret, self.epoch, candidate)
        tags = []
        for rank in self.contributors:
            secret_path = Path(self.spool) / ('client_secret_{}.pt'.format(rank))
            state = torch.load(secret_path, map_location='cpu', weights_only=False)
            tag_start = time.perf_counter()
            tags.append(samp_verify.client_tags(state['own_input'], seed, state['offsets']))
            self.client_tag_seconds.append(time.perf_counter() - tag_start)
            secret_path.unlink()
            del state

        # Client-side verification: offsets from t summed shares, then the
        # state machine's range and s = 9 projection check.
        verify_start = time.perf_counter()
        holders = sorted(self.summed_offset_shares)[: self.args.threshold]
        offsets = samp_verify.aggregate_offsets(
            {holder: self.summed_offset_shares[holder] for holder in holders},
            self.args.threshold,
        )
        verifier_seed = samp_verify.challenge_seed(setup_secret, self.epoch, candidate)
        try:
            samp_verify.verify_candidate(
                candidate,
                contributor_count=len(self.contributors),
                signed_bits=self.args.quan_bits,
                seed=verifier_seed,
                offsets=offsets,
                tag_sums=samp_verify.sum_vectors(tags),
            )
        except ProtocolViolation as error:
            raise ValueError('Sequential SAMP verification failed: {}'.format(error)) from error
        self.verification_seconds = time.perf_counter() - verify_start

    def decode(self):
        if not self.args.enc:
            return self.value.tolist()
        if self.args.algorithm == 'paillier' and self.args.use_threshold:
            combine_start = time.perf_counter()
            packed = samp_utils.samp_decrypt_packed(self.value, self.paillier)
            self.decrypt_or_combine_seconds = time.perf_counter() - combine_start
            self.combine_mode = 'simulated_server_decrypt'
            # The combiner unpacks the candidate x* (canonical range check).
            decode_start = time.perf_counter()
            candidate = samp_utils.samp_unpack_signed(
                packed,
                self.slot_bits,
                self.packed_batch_size,
                self.total_params,
                self.args.quan_bits,
                len(self.contributors),
            )
            self.decode_seconds = time.perf_counter() - decode_start
            self._verify_candidate(candidate)
            dequantize_start = time.perf_counter()
            result = samp_utils.samp_dequantize(
                candidate,
                self.args.quan_bits,
                alpha=self.args.quan_alpha,
                aggregation_weight=self.args.quant_weight_scale,
            ).tolist()
            self.decode_seconds += time.perf_counter() - dequantize_start
            return result
        if self.args.algorithm == 'paillier':
            result, timing = paillier_dec(
                self.value, self.paillier, self.total_params, self.args, return_timing=True
            )
            self.decrypt_or_combine_seconds = timing['decrypt_seconds']
            self.decode_seconds = timing['decode_seconds']
            self.combine_mode = 'standard_decrypt'
            return result.tolist()
        if self.args.algorithm == 'bfv' and self.args.use_threshold:
            with open(os.path.join(self.args.data_dir, 'bfv_ctx_full'), 'rb') as handle:
                full_context = ts.context_from(handle.read())
            secret_key = full_context.secret_key()
            decrypt_start = time.perf_counter()
            quantized = []
            for serialized in self.value:
                quantized.extend(ts.BFVVector.load(self.context, serialized).decrypt(secret_key))
            self.decrypt_or_combine_seconds = time.perf_counter() - decrypt_start
            self.combine_mode = 'simulated_server_decrypt'
            # The candidate x*: the signed slot sums, padding dropped.
            decode_start = time.perf_counter()
            candidate = [int(value) for value in quantized[:self.total_params]]
            self.decode_seconds = time.perf_counter() - decode_start
            self._verify_candidate(candidate)
            dequantize_start = time.perf_counter()
            result = samp_utils.samp_dequantize(
                candidate,
                self.args.quan_bits,
                alpha=self.args.quan_alpha,
                aggregation_weight=self.args.quant_weight_scale,
            ).tolist()
            self.decode_seconds += time.perf_counter() - dequantize_start
            return result
        if self.args.algorithm == 'bfv':
            with open(os.path.join(self.args.data_dir, 'bfv_ctx_full'), 'rb') as handle:
                full_context = ts.context_from(handle.read())
            secret_key = full_context.secret_key()
            result, timing = bfv_dec(
                self.value,
                self.context,
                secret_key,
                self.args.isBatch,
                self.args.quan_bits,
                self.args.n_clients,
                batch_size=self.args.enc_batch_size,
                alpha=self.args.quan_alpha,
                aggregation_weight=self.args.quant_weight_scale,
                return_timing=True,
            )
            self.decrypt_or_combine_seconds = timing['decrypt_seconds']
            self.decode_seconds = timing['decode_seconds']
            self.combine_mode = 'standard_decrypt'
            return result.tolist()[:self.total_params]
        secret_key = self.context.secret_key()
        decrypt_start = time.perf_counter()
        result = []
        for serialized in self.value:
            result.extend(ts.CKKSVector.load(self.context, serialized).decrypt(secret_key))
        self.decrypt_or_combine_seconds = time.perf_counter() - decrypt_start
        self.combine_mode = 'standard_decrypt'
        return result[:self.total_params]


def _finalize_client_checkpoint(args, rank, epoch, model, optimizer_state, rng_state):
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    optimizer.load_state_dict(optimizer_state)
    return save_client_checkpoint(args, rank, epoch, model, optimizer, rng_state=rng_state)


def run_sequential(
    args,
    kwargs_IPC,
    device,
    client_train_datasets,
    server_test_sets,
    train_weights,
    test_weights,
    kwargs,
):
    """Run one short-lived client process at a time and aggregate incrementally."""
    if args.isSelection or args.isSpars != 'full':
        raise ValueError('Sequential client mode currently requires full participation and full updates')
    if args.use_threshold and args.algorithm == 'ckks':
        raise ValueError('Sequential client mode does not support threshold CKKS')

    model = model_init(args.dataset, device)
    resume_state = restore_server_state(args, model)
    if resume_state is not None:
        model.load_state_dict(resume_state['global_model_state'])
    params, params_num, layer_shape = params_tolist(model)
    total_params = len(params)
    test_loader = torch.utils.data.DataLoader(server_test_sets, batch_size=args.batch_size)

    accuracy_list = list(resume_state.get('accuracy_list', [])) if resume_state else []
    loss_list = list(resume_state.get('loss_list', [])) if resume_state else []
    time_list = list(resume_state.get('time_list', [])) if resume_state else []
    participation = list(resume_state.get('participation_list', [0] * args.n_clients)) if resume_state else [0] * args.n_clients
    total_ciphertext_size = resume_state.get('total_ciphertext_size', 0) if resume_state else 0
    cipher_size_list = list(resume_state.get('cipher_size_list', [])) if resume_state else []
    prior_elapsed = float(resume_state.get('elapsed_time', 0.0)) if resume_state else 0.0
    started = time.time() - prior_elapsed

    spool = Path(args.data_dir).resolve() / ('sequential_spool_{}'.format(os.getpid()))
    spool.mkdir(parents=True, exist_ok=False)
    crypto_config = {}
    if args.enc and args.algorithm == 'paillier':
        crypto_config['paillier_public_key'] = kwargs_IPC['enc_tools']['cls_paillier'].get_public_key()
    if args.enc and args.use_threshold and args.algorithm in ('paillier', 'bfv'):
        logging('Sequential SAMP verifies the candidate with the state machine check (s = 9, post-candidate tags); threshold combine remains simulated', args)

    try:
        for epoch in range(getattr(args, 'start_epoch', 0), args.epochs):
            round_start = time.perf_counter()
            global_path = spool / 'global.pt'
            torch.save(_cpu_state_dict(model), global_path)
            optimizer_paths = []
            train_times = []
            encode_times = []
            encryption_times = []
            proof_times = []
            serialize_times = []
            quantization_rows = []

            process = mp.Process(
                target=_round_clients_worker,
                args=(epoch, args, device, client_train_datasets, kwargs, train_weights,
                      str(global_path), str(spool), crypto_config),
            )
            process.start()
            process.join()
            if process.exitcode != 0:
                raise RuntimeError('Sequential round worker failed with exit code {}'.format(process.exitcode))

            # Load the server-side HE context only after the client runtime exits.
            # This avoids repeated TenSEAL thread-pool initialization across spawned
            # client processes while keeping at most one client model resident.
            aggregator = _IncrementalAggregator(args, kwargs_IPC, total_params, train_weights, epoch)
            aggregator.spool = spool
            for rank in range(args.n_clients):
                upload_path = spool / ('upload_{}.pt'.format(rank))
                if not upload_path.exists():
                    raise RuntimeError('Sequential client {} did not produce an upload'.format(rank))
                upload = torch.load(upload_path, map_location='cpu', weights_only=False)
                upload['_path'] = str(upload_path)
                logging('client {} sequential train time: {:.4f}s'.format(rank, upload['train_time']), args)
                train_times.append(float(upload['train_time']))
                encode_times.append(float(upload.get('encode_time', 0.0)))
                encryption_times.append(float(upload.get('encryption_time', 0.0)))
                proof_times.append(float(upload.get('proof_time', 0.0)))
                serialize_times.append(float(upload.get('serialize_time', 0.0)))
                quantization_row = upload.pop('quantization_diagnostics', None)
                if quantization_row is not None:
                    quantization_rows.append(quantization_row)
                optimizer_path = spool / ('optimizer_{}.pt'.format(rank))
                torch.save({
                    'optimizer_state': upload.pop('optimizer_state'),
                    'rng_state': upload.pop('rng_state'),
                }, optimizer_path)
                optimizer_paths.append(optimizer_path)
                aggregator.add(upload)
                upload_path.unlink()
                del upload
                gc.collect()
                participation[rank] += 1

            global_weights = aggregator.decode()
            model_update_start = time.perf_counter()
            current, params_num, layer_shape = params_tolist(model)
            params_tomodel(model, global_weights, params_num, layer_shape, args, current)
            model_update_time = time.perf_counter() - model_update_start

            client_checkpoint_start = time.perf_counter()
            for rank, optimizer_path in enumerate(optimizer_paths):
                client_state = torch.load(optimizer_path, map_location='cpu', weights_only=False)
                _finalize_client_checkpoint(
                    args, rank, epoch, model,
                    client_state['optimizer_state'], client_state['rng_state'],
                )
                del client_state
                optimizer_path.unlink()
            del optimizer_paths
            gc.collect()
            client_checkpoint_time = time.perf_counter() - client_checkpoint_start

            evaluation_start = time.perf_counter()
            server_acc, server_loss = test_epoch(model, device, test_loader)
            evaluation_time = time.perf_counter() - evaluation_start
            accuracy_list.append(server_acc)
            loss_list.append(server_loss)
            elapsed = round(time.time() - started, 2)
            time_list.append(elapsed)
            total_ciphertext_size += aggregator.uplink_bytes if args.enc else 0
            cipher_size_list.append(aggregator.uplink_bytes if args.enc else 0)

            paper_agg_time = max(
                [e + c + p for e, c, p in zip(encode_times, encryption_times, proof_times)],
                default=0.0,
            ) + aggregator.homomorphic_aggregate_seconds
            logging('[Epoch {}] Server homomorphic aggregation time: {:.4f}s'.format(
                epoch, aggregator.homomorphic_aggregate_seconds), args)
            logging('[Epoch {}] Server decrypt/combine time: {:.4f}s ({})'.format(
                epoch, aggregator.decrypt_or_combine_seconds, aggregator.combine_mode), args)
            logging('[Epoch {}] Decode time: {:.4f}s; verification time: {:.4f}s'.format(
                epoch, aggregator.decode_seconds, aggregator.verification_seconds), args)
            logging('[Epoch {}] Paper Agg Time: {:.4f}s'.format(epoch, paper_agg_time), args)
            logging('[Epoch {}] Sequential resident clients: 1/{}'.format(epoch, args.n_clients), args)
            logging('[Epoch {}] Client encryption max: {:.4f}s'.format(epoch, max(encryption_times, default=0.0)), args)
            logging('***********Server epoch {}, Clients accuracy:{}, loss:{}%***********\n'.format(
                epoch, server_acc, server_loss), args)
            logging('[Epoch {}] Total sequential round time: {:.4f}s'.format(epoch, time.perf_counter() - round_start), args)

            checkpoint_start = time.perf_counter()
            path = save_server_checkpoint(
                args, epoch, model, accuracy_list, loss_list, time_list, participation,
                total_ciphertext_size, cipher_size_list, elapsed,
            )
            if path is not None:
                logging('Checkpoint committed for completed epoch {}: {}'.format(epoch, path), args)
            checkpoint_time = client_checkpoint_time + time.perf_counter() - checkpoint_start

            round_wall = time.perf_counter() - round_start
            online_protocol = (
                sum(encode_times) + sum(encryption_times) + sum(proof_times) +
                sum(serialize_times) + sum(aggregator.client_tag_seconds) +
                aggregator.homomorphic_aggregate_seconds +
                aggregator.decrypt_or_combine_seconds + aggregator.verification_seconds +
                aggregator.decode_seconds + model_update_time
            )
            quant_total = sum(row['total_values'] for row in quantization_rows)
            quant_clipped = sum(row['clipped_values'] for row in quantization_rows)
            if quant_total:
                quant_mae = sum(
                    row['quantization_mae'] * row['total_values']
                    for row in quantization_rows
                ) / quant_total
                quant_rmse = np.sqrt(sum(
                    (row['quantization_rmse'] ** 2) * row['total_values']
                    for row in quantization_rows
                ) / quant_total)
            else:
                quant_mae = ''
                quant_rmse = ''
            phase_row = {
                'run_id': Path(getattr(args, 'log_file_path', 'unknown')).stem,
                'epoch': epoch,
                'dataset': args.dataset,
                'n_clients': args.n_clients,
                'threshold': args.threshold if args.use_threshold else '',
                'scheme': _scheme_name(args),
                'execution_mode': 'sequential_clients_v1',
                'client_threads': getattr(args, 'sequential_client_threads', 4),
                'seed': args.seed,
                'split': args.split,
                'batch_size': args.batch_size,
                'learning_rate': args.lr,
                'device': str(device),
                'quan_bits': args.quan_bits,
                'quan_alpha': args.quan_alpha,
                'enc_batch_size': args.enc_batch_size,
                'combine_mode': aggregator.combine_mode,
                'partial_decrypt_mode': 'not_implemented' if args.use_threshold else 'not_applicable',
                'verification_mode': (
                    'state_machine_projection_s9' if _runs_samp_check(args)
                    else ('not_implemented' if args.use_threshold else 'not_applicable')
                ),
                'setup_seconds': getattr(args, 'crypto_setup_seconds', 0.0) if epoch == 0 else 0.0,
                'local_train_sum_seconds': sum(train_times),
                'local_train_max_seconds': max(train_times, default=0.0),
                'client_encode_sum_seconds': sum(encode_times),
                'client_encode_max_seconds': max(encode_times, default=0.0),
                'client_encrypt_sum_seconds': sum(encryption_times),
                'client_encrypt_max_seconds': max(encryption_times, default=0.0),
                'client_proof_sum_seconds': sum(proof_times),
                'client_proof_max_seconds': max(proof_times, default=0.0),
                'client_serialize_sum_seconds': sum(serialize_times),
                'client_serialize_max_seconds': max(serialize_times, default=0.0),
                'client_tag_sum_seconds': sum(aggregator.client_tag_seconds),
                'client_tag_max_seconds': max(aggregator.client_tag_seconds, default=0.0),
                'projections': samp_verify.PROJECTIONS if _runs_samp_check(args) else '',
                'member_offset_sum_max_seconds': (
                    max(aggregator.member_offset_sum_seconds.values(), default=0.0)
                    if _runs_samp_check(args) else ''
                ),
                'client_crypto_sum_seconds': sum(encode_times) + sum(encryption_times) + sum(proof_times),
                'client_crypto_max_seconds': max(
                    [e + c + p for e, c, p in zip(encode_times, encryption_times, proof_times)],
                    default=0.0,
                ),
                'uplink_bytes': aggregator.uplink_bytes,
                'server_homomorphic_aggregate_seconds': aggregator.homomorphic_aggregate_seconds,
                'partial_decrypt_seconds': '',
                'server_decrypt_or_combine_seconds': aggregator.decrypt_or_combine_seconds,
                'verification_seconds': (
                    aggregator.verification_seconds if _runs_samp_check(args) else ''
                ),
                'decode_seconds': aggregator.decode_seconds,
                'model_update_seconds': model_update_time,
                'evaluation_seconds': evaluation_time,
                'checkpoint_seconds': checkpoint_time,
                'paper_agg_time_seconds': paper_agg_time,
                'online_compute_seconds': online_protocol,
                'online_protocol_seconds': online_protocol,
                'network_seconds': 'not_measured',
                'round_wall_seconds': round_wall,
                'quant_total_values': quant_total if quantization_rows else '',
                'quant_clipped_values': quant_clipped if quantization_rows else '',
                'quant_clipped_fraction': (
                    quant_clipped / quant_total if quant_total else ''
                ),
                'quant_max_abs_input': (
                    max(row['max_abs_input'] for row in quantization_rows)
                    if quantization_rows else ''
                ),
                'quant_effective_alpha': (
                    quantization_rows[0]['effective_alpha']
                    if quantization_rows else ''
                ),
                'quant_max_abs_over_alpha': (
                    max(row['max_abs_over_alpha'] for row in quantization_rows)
                    if quantization_rows else ''
                ),
                'quantization_step': (
                    quantization_rows[0]['quantization_step']
                    if quantization_rows else ''
                ),
                'quantization_mae': quant_mae,
                'quantization_rmse': quant_rmse,
                'accuracy': server_acc,
                'loss': server_loss,
            }
            _append_phase_csv(args, phase_row)
            logging('[Epoch {}] Phase timing: {}'.format(epoch, phase_row), args)
            del aggregator
            gc.collect()

        logging('Accuracy list: {}%.'.format(accuracy_list), args)
        logging('Loss list:{}'.format(loss_list), args)
        logging('Participate list: {}.'.format(participation), args)
    finally:
        shutil.rmtree(spool, ignore_errors=True)
