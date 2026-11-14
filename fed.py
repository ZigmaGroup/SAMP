import os
import torch
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

import numpy as np

from utils.util import logging
from client import client_process
from server import server_process
from utils.dataset import load_dataset, load_exist
from utils.util import init_prop
from client import params_tolist
from models.model import LeNet_mnist, CNN_fmnist, resnet20, CNN_cifar
from models.resnet50 import resnet50


def model_init(dataset, device):
    """
    Model initialization.

    Args:
        dataset (`str`):
            Name of dataset.
        device (`str`):
            Training on GPU or MPS or CPU.

    Returns:
        model (`OrderDict`):
            Model for dataset.
    """
    if dataset == 'MNIST':
        model = LeNet_mnist().to(device)
    elif dataset == 'FashionMNIST':
        model = CNN_fmnist().to(device)
        # model = resnet20(in_channels=1,num_classes=10).to(device)
    elif dataset == 'CIFAR10':
        model = resnet20(in_channels=3, num_classes=10).to(device)
    elif dataset == 'CIFAR100':
        model = resnet50(in_channels=3, num_classes=100).to(device)
    else:
        raise ValueError("Datset name is invalid, please input MNIST, FashionMNIST, CIFAR10 or CIFAR100")
    return model


def run(args, kwargs_IPC, device):
    """
    Run fucntion to launch server and clients processes.

    Args:
        args (`arg_parse`):
            Hyper-parameters.
        kwargs_IPC (`dict`):
            Parameters for IPC communication.
        device (`str`):
            Training on GPU or MPS or CPU.
    Returns:
        None.
    """
    from utils.checkpoint import prepare_resume
    resume_state = prepare_resume(args)
    if resume_state is not None:
        logging(
            "Resuming from completed epoch {}; next epoch is {}.".format(
                resume_state['completed_epoch'], args.start_epoch
            ),
            args,
        )

    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    try:
        if not os.path.exists(train_file):
            client_train_datasets, client_test_datasets, data_info, server_test_sets = load_dataset(args)
            print("Generate new files!")
        else:
            client_train_datasets, client_test_datasets, data_info, server_test_sets = load_exist(args)
            print("Load last files!")
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {e}")

    train_weights, test_weights = init_prop(client_train_datasets, client_test_datasets, args.n_clients)
    # Encrypted clients upload pre-weighted models.  All clients must use one
    # common quantization scale; the largest aggregation weight is the tight
    # safe bound for both equal and sample-count-weighted FedAvg.
    args.quant_weight_scale = max(train_weights) if args.weighted else 1.0 / args.n_clients

    logging("training weights: {}".format(train_weights), args)
    logging("testing weights:{}".format(test_weights), args)
    for idx in range(args.n_clients):
        logging('client{}, train samples {},test samples {}'.format(
            idx, len(client_train_datasets[idx]), len(client_test_datasets[idx])), args)
    logging("data split finished!", args)

    kwargs = {'batch_size': args.batch_size,
              'shuffle': True, 'drop_last': True}
    if args.cuda and torch.cuda.is_available():
        kwargs.update({'num_workers': 0,
                       'pin_memory': True,
                       })

    model = model_init(args.dataset, device)
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())

    # enc_tool for paillier algorithm
    if args.enc and args.algorithm == 'paillier':
        # BatchCrypt: Server needs total_params for decryption
        if not kwargs_IPC.get('use_threshold', False):
            # Standard Paillier (BatchCrypt): Server holds full key
            enc_tools = kwargs_IPC['enc_tools']
            enc_tools.update({'total_params': total_sum})
            kwargs_IPC.update({'enc_tools': enc_tools})
        # For threshold mode, total_params is handled differently

    # number of batchs for processing
    batch_num = int(np.ceil(total_sum / args.enc_batch_size))
    if args.enc and args.isBatch:
        logging("Batch num:{}".format(batch_num), args)

    if getattr(args, 'sequential_clients', False):
        from sequential import run_sequential
        logging('Execution mode: sequential clients (maximum resident clients: 1)', args)
        run_sequential(
            args, kwargs_IPC, device, client_train_datasets, server_test_sets,
            train_weights, test_weights, kwargs,
        )
        print('Final end')
        logging('Final End', args)
        return


    processes = []
    try:
        process_runtime = kwargs_IPC.get('real_threshold_runtime')
        if process_runtime:
            from real_threshold.legacy_bfv_runtime import split_process_runtime

            public_runtime, client_runtimes = split_process_runtime(
                process_runtime, args.n_clients
            )
            server_kwargs_IPC = dict(kwargs_IPC)
            server_kwargs_IPC['real_threshold_runtime'] = public_runtime
        else:
            client_runtimes = ()
            public_runtime = None
            server_kwargs_IPC = kwargs_IPC

        for rank in range(args.n_clients + 1):
            # for server
            if rank == 0:
                print("--------------------------")
                p = mp.Process(target=server_process, args=(
                args, server_kwargs_IPC, total_sum, batch_num, train_weights, test_weights, server_test_sets, kwargs))
            # for clients
            else:
                print("=======")
                if rank - 1 >= len(client_train_datasets) or rank - 1 >= len(client_test_datasets):
                    raise IndexError(f"Client rank {rank - 1} exceeds dataset size")
                client_kwargs_IPC = kwargs_IPC
                if public_runtime is not None:
                    client_kwargs_IPC = dict(kwargs_IPC)
                    client_kwargs_IPC['real_threshold_runtime'] = client_runtimes[rank - 1]
                p = mp.Process(target=client_process, args=(rank - 1, args, model, device,
                                                            client_train_datasets[rank - 1], client_test_datasets[rank - 1],
                                                            kwargs, client_kwargs_IPC, train_weights))
            p.start()
            processes.append(p)
        
        # Wait for all processes to complete
        for p in processes:
            p.join()
        failures = [
            (p.pid, p.exitcode) for p in processes if p.exitcode not in (0, None)
        ]
        if failures:
            raise RuntimeError(f"FL child process failures: {failures}")

    except Exception as e:
        # Clean up processes on error
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        raise RuntimeError(f"Failed to start or run processes: {e}")

    print("Final end")
    logging('Final End', args)
