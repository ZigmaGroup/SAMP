
import argparse
import os
from pathlib import Path
# Disable PyTorch telemetry to avoid hangs when the network is unavailable or
# telemetry endpoints are unreachable (observed on this machine).
os.environ['TORCH_DISABLE_TELEMETRY'] = '1'
import torch
import torch.multiprocessing as mp
from utils.util import logging
import random
import time
import numpy as np
import tenseal as ts
from fed import run
from encryption.paillier import PaillierCipher
from encryption.dkg import TPSetup


def arg_parse():
    parser = argparse.ArgumentParser()

    # dataset and parameters
    parser.add_argument('--dataset', type=str, default='MNIST',
                        help='datasets: MNIST, FashionMNIST, CIFAR10, CIFAR100')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--epochs', type=int, default=50, metavar='N',
                        help='number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001)')
    parser.add_argument('--weighted', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=False,
                        help='Use weighted aggregation (true/false)')
    parser.add_argument('--n_clients', type=int, default= 8, metavar='N',
                        help='how many training processes to use (default: 10)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='momentum (default: 0.9)')


    # data split
    parser.add_argument('--n_shards', type=int, default=5,
                        help='number of shards')
    parser.add_argument('--alpha', type=float, default=1,
                        help='parameter of dirichlet')
    parser.add_argument('--sgm', type=float, default=0.3,
                        help='parameter of unbalance')
    parser.add_argument('--split', type=str, default='iid',
                        help='split method: iid or non-iid')
    parser.add_argument('--noniid_method', type=str, default='dirichlet',
                        help='noniid method: pathological or dirichlet')
    # modules
    parser.add_argument('--enc', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=True,
                        help='enc or not (true/false)')
    parser.add_argument('--isSelection', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=False,
                        help='Client selection or not (true/false)')
    parser.add_argument('--isSpars', type=str, default='full',
                        help='sparsification method: topk or randk or full')
    # sparsification
    parser.add_argument('--topk' ,type=float ,default=0.2,
                        help='sparfication fraction')

    # encryption paramsy
    parser.add_argument('--isBatch', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=True,
                        help='Batch HE or not (true/false)')
    parser.add_argument('--cipher_count', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=True,
                        help='ciphertext size (true/false)')
    parser.add_argument('--algorithm' ,type=str ,default='ckks',
                        help='HE algorithm: paillier, ckks')
    parser.add_argument('--quan_bits' ,type=int ,default=16,
                        help='quantification bits')
    parser.add_argument('--quan_alpha' ,type=float ,default=5.0,
                        help='quantification clipping range (default: 5.0)')
    parser.add_argument('--quant_diagnostics',
                        type=lambda x: x.lower() in ['true', '1', 'yes', 'on'],
                        default=False,
                        help='record clipping and quantization-error diagnostics')
    # threshold encryption
    parser.add_argument('--threshold', type=int, default=None,
                        help='Threshold for threshold encryption (t). If None, uses standard encryption.')
    parser.add_argument('--use_threshold', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=False,
                        help='Use threshold encryption protocol (true/false)')
    parser.add_argument('--real_threshold_services', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=False,
                        help='Use release-gated OpenFHE services instead of legacy threshold simulation')
    parser.add_argument('--real_threshold_base_port', type=int, default=42000,
                        help='First loopback port for single-host threshold services')
    parser.add_argument('--real_threshold_run_dir', type=str, default='',
                        help='Fresh state directory for the real-threshold service run')
    # 80 for paillier, 4096 for ckks
    parser.add_argument('--enc_batch_size' ,type=int ,default=4096,
                        help='Batch Encryption size')

    # selection
    parser.add_argument('--sim_len' ,type=int ,default=200,
                        help='lsh matrix width')

    # device and logdir
    parser.add_argument('--cuda', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'] if isinstance(x, str) else bool(x), default=True,
                        help='enables CUDA training (true/false)')
    parser.add_argument('--mps', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'] if isinstance(x, str) else bool(x), default=False,
                        help='enables macOS GPU training (true/false)')
    parser.add_argument("--log_dir", type=str,
                        default="log", help="directory of logs")
    parser.add_argument("--data_dir", type=str,
                        default="data_dir/", help="directory of logs")
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--randk_seed', type=int, default=12, help='random k packages seed')
    parser.add_argument('--dataset_dir', type=str, default='./data',
                        help='torchvision dataset cache directory (default: ./data)')
    parser.add_argument('--checkpoint_dir', type=str, default='',
                        help='directory for round-boundary checkpoints; empty disables saving')
    parser.add_argument('--resume', nargs='?', const='auto', default=None,
                        help='resume from checkpoint_dir; auto starts fresh when none exists')
    parser.add_argument('--sequential_clients', type=lambda x: x.lower() in ['true', '1', 'yes', 'on'], default=False,
                        help='run one short-lived client process at a time to reduce resident memory')
    parser.add_argument('--sequential_client_threads', type=int, default=4,
                        help='PyTorch CPU threads used by the single resident sequential client')

    return parser.parse_args()


def seed_everything(seed ,is_cuda):
    """
    Seed function for randomization

    Args:
        seed (`int`):
            The seed in the parameters.
        is_cuda (`bool`):
            Whether to enable CUDA training.
    Returns:
        None
    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # initialize the gpu device id
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if is_cuda:
        torch.cuda.manual_seed_all(is_cuda)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def init_logger(log_dir, dataset, args):
    """
    Initialize logger with timestamped log file name

    Args:
        log_dir: The directory to save log files.
        dataset: Dataset name.
        args: Arguments object to determine scheme name.
    Returns:
        None
    """
    from utils.util import get_scheme_name
    from datetime import datetime
    try:
        os.makedirs(log_dir, exist_ok=True)
        scheme_name = get_scheme_name(args)
        # 生成时间戳：YYYYMMDD_HHMMSS
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f"{dataset}_{scheme_name}_{timestamp}.log")
        # 保存日志文件路径到 args，供 logging 函数使用
        args.log_file_path = log_file
    except OSError as e:
        raise OSError(f"Failed to initialize logger: {e}")


def ckks_init(data_dir):
    """
    Initialize and write context in CKKS encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.
    """
    try:
        os.makedirs(data_dir, exist_ok=True)
        ckks_ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
        ckks_ctx.global_scale=2**40
        ckks_ctx.generate_galois_keys()
        params = ckks_ctx.serialize(save_secret_key=True)
        ckks_file = os.path.join(data_dir, 'context_params')
        with open(ckks_file, "wb") as f:
            f.write(params)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize CKKS context: {e}")

def bfv_init(data_dir):
    """
    Initialize and write context in BFV encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.
    """
    try:
        os.makedirs(data_dir, exist_ok=True)
        bfv_ctx = ts.context(ts.SCHEME_TYPE.BFV, poly_modulus_degree=8192, plain_modulus=1032193)
        params = bfv_ctx.serialize(save_secret_key=True)
        bfv_file = os.path.join(data_dir, 'bfv_ctx')
        with open(bfv_file, "wb") as f:
            f.write(params)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize BFV context: {e}")

def paillier_init():
    """
    Initialize context in paillier encryption mode.

    Args:
        None.

    Returns:
        enc_tools (`dict`):
            cls_paillier (`context`):
                PaillierCipher context (with full key pair for server).
            mod (`int`):
                mod size.
            num_bits_per_batch (`int`):
                bit length for one package.
    """
    try:
        enc_tools = {}
        cls_paillier = PaillierCipher()
        cls_paillier.generate_key(n_length=2048)
        mod = pow(cls_paillier.get_n() ,2)

        enc_tools['cls_paillier'] = cls_paillier
        enc_tools['mod'] = mod
        enc_tools['num_bits_per_batch'] = (cls_paillier.get_n() ** 2).bit_length()
        return enc_tools
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Paillier cipher: {e}")


def paillier_init_client_only(public_key):
    """
    Initialize Paillier cipher for client (public key only, no private key).
    This is for BatchCrypt mode where only server holds the private key.

    Args:
        public_key: PaillierPublicKey instance

    Returns:
        cls_paillier: PaillierCipher with only public key (no private key)
    """
    from encryption.paillier import PaillierCipher
    cls_paillier = PaillierCipher()
    cls_paillier.set_public_key(public_key)
    # Note: privacy_key is None, client cannot decrypt
    return cls_paillier


def IPC_init(n_clients):
    """
    IPC communication between processes.

    Args:
        n_clients (`int` ):
            The num of clients to participate.
    Returns:
        `dict`: The locks, pipes, queues, flag, event in multiprocessing communication.
                lock_print, queue_lock (`Lock`):
                    Process lock for print and logging.
                flag (`Value`):
                    Record whether the iteration is terminated.
                e, e_server (`Event`):
                    Synchronization with clients.
                pipes, send_pipes (`Pipe`):
                    (Encrypted) gradients send to the server.
                queues, acc_queue, hash_queue, clients_queues (`Queue`):
                    Server send (encrypted) aggregated gradients to clients,
                    clients send local accuracy to the server,
                    clients send hash value to the server,
                    server send clients selected in the next epoch.
    """
    lock_print = mp.Lock()
    queue_lock = mp.Lock()

    flag = mp.Value('b', False)

    e = mp.Event()
    e_server = mp.Event()

    pipes = [mp.Pipe() for _ in range(n_clients)]
    send_pipes = [mp.Pipe() for _ in range(n_clients)]

    queues = [mp.Queue(1) for _ in range(n_clients)]
    acc_queue = mp.Queue(n_clients)
    hash_queue = mp.Queue(n_clients)
    clients_queues = mp.Queue(n_clients)

    kwargs_IPC = {'lock': lock_print, 'e': e, 'client_pipes': pipes, 'queues': queues, 'flag': flag,
                  'e_server': e_server, 'acc_queue': acc_queue, 'hash_queue': hash_queue, 'queue_lock': queue_lock,
                  'clients_queues': clients_queues, 'send_pipes': send_pipes, }

    return kwargs_IPC

def device_init(is_cuda,is_mps):
    """
    Determine which device to train on.

    Args:
        is_cuda (`bool`):
            Whether to enable CUDA training.
        is_mps (`bool`):
            Whether to enable mps training.
    Returns:
        None
    """
    use_cuda = is_cuda and torch.cuda.is_available()
    use_mps = is_mps and torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device

def main():
    """
    Main function.

    """
    mp.set_start_method('spawn', force=True)
    args = arg_parse()

    # Validate parameters
    if args.n_clients < 1:
        raise ValueError(f"n_clients must be >= 1, got {args.n_clients}")
    
    if args.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {args.epochs}")
    
    if args.dataset not in ['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR100']:
        raise ValueError(f"Invalid dataset: {args.dataset}. Must be one of: MNIST, FashionMNIST, CIFAR10, CIFAR100")
    
    if args.enc:
        if args.algorithm not in ['ckks', 'paillier', 'bfv']:
            raise ValueError(f"Invalid algorithm: {args.algorithm}. Must be one of: ckks, paillier, bfv")
        
        if args.use_threshold:
            # Validate threshold parameter
            if args.threshold is None:
                args.threshold = (args.n_clients // 2) + 1  # Default: majority threshold
            elif args.threshold < 2:
                raise ValueError(f"threshold must be >= 2, got {args.threshold}")
            elif args.threshold > args.n_clients:
                raise ValueError(f"threshold ({args.threshold}) cannot be greater than n_clients ({args.n_clients})")
    
    if args.real_threshold_services:
        if not args.enc or not args.use_threshold or args.algorithm != 'bfv':
            raise ValueError(
                "--real_threshold_services currently requires "
                "--enc True --use_threshold True --algorithm bfv"
            )
        if args.sequential_clients:
            raise ValueError("real BFV services currently require the multiprocessing FL path")
        if args.isSelection or args.isSpars != 'full':
            raise ValueError(
                "the real BFV bridge currently requires all configured clients "
                "and --isSpars full"
            )
        if args.threshold != 3:
            raise ValueError(
                "the online BFV service path currently requires all three key holders; "
                "use --threshold 3"
            )
        if not (1024 <= args.real_threshold_base_port <= 65528):
            raise ValueError("real_threshold_base_port must leave seven valid consecutive ports")
    if args.isSpars not in ['full', 'topk', 'randk']:
        raise ValueError(f"Invalid sparsification method: {args.isSpars}. Must be one of: full, topk, randk")
    
    if args.isSpars in ['topk', 'randk']:
        if not (0 < args.topk <= 1):
            raise ValueError(f"topk must be in (0, 1], got {args.topk}")
    
    if args.enc_batch_size < 1:
        raise ValueError(f"enc_batch_size must be >= 1, got {args.enc_batch_size}")

    if args.sequential_client_threads < 1:
        raise ValueError(f"sequential_client_threads must be >= 1, got {args.sequential_client_threads}")

    if args.quant_diagnostics and not args.sequential_clients:
        raise ValueError("quant_diagnostics currently requires sequential_clients=True")
    
    if args.quan_bits < 1:
        raise ValueError(f"quan_bits must be >= 1, got {args.quan_bits}")

    # Ensure directories exist
    try:
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.data_dir, exist_ok=True)
    except OSError as e:
        raise OSError(f"Failed to create directories: {e}")

    seed_everything(args.seed, args.cuda)

    init_logger(args.log_dir, args.dataset, args)

    device = device_init(args.cuda,args.mps)

    kwargs_IPC = IPC_init(args.n_clients)

    runtime_supervisor = None
    setup_start = time.perf_counter()
    if args.enc:
        if args.use_threshold:
            if args.real_threshold_services:
                from real_threshold.legacy_bfv_runtime import BFVRuntimeSupervisor

                if args.real_threshold_run_dir:
                    runtime_dir = Path(args.real_threshold_run_dir).resolve()
                else:
                    runtime_dir = (
                        Path(args.data_dir).resolve()
                        / "real-threshold-runs"
                        / f"bfv-{int(time.time())}-{os.getpid()}"
                    )
                runtime_supervisor = BFVRuntimeSupervisor(
                    runtime_dir,
                    args.real_threshold_base_port,
                    args.n_clients,
                    args.quan_bits,
                )
                real_runtime = runtime_supervisor.start()
                kwargs_IPC.update(
                    {
                        'real_threshold_runtime': real_runtime,
                        'use_threshold': True,
                    }
                )
                logging(
                    "Real threshold mode: three OpenFHE key-holder processes and "
                    "four witness processes on one physical host.",
                    args,
                )
            else:
                # Historical threshold-shaped functional simulation only.
                threshold_setup = TPSetup(
                    security_param=128,
                    threshold=args.threshold,
                    num_clients=args.n_clients,
                    data_dir=args.data_dir,
                    algorithm=args.algorithm
                )
                kwargs_IPC.update({
                    'threshold_setup': threshold_setup,
                    'use_threshold': True
                })
                if args.algorithm == 'paillier':
                    if threshold_setup.get('paillier_cipher') is None:
                        raise ValueError("Paillier threshold setup did not produce a cipher")
                    cls_paillier = threshold_setup['paillier_cipher']
                    n = cls_paillier.get_n()
                    enc_tools = {
                        'cls_paillier': cls_paillier,
                        'mod': n * n,
                        'num_bits_per_batch': (n * n).bit_length()
                    }
                    kwargs_IPC.update({'enc_tools': enc_tools})
        else:
            if args.algorithm == 'ckks':
                ckks_init(args.data_dir)
            elif args.algorithm == 'paillier':
                enc_tools = paillier_init()
                kwargs_IPC.update({'enc_tools': enc_tools})
                public_key = enc_tools['cls_paillier'].get_public_key()
                kwargs_IPC.update({'paillier_public_key': public_key})
            elif args.algorithm == 'bfv':
                bfv_init(args.data_dir)
            else:
                raise ValueError("invalid algorithm!")
            kwargs_IPC.update({'use_threshold': False})
    args.crypto_setup_seconds = time.perf_counter() - setup_start
    logging('Crypto setup/key generation time: {:.6f}s'.format(args.crypto_setup_seconds), args)

    logging("Basic information: device {}, learning rate {}, num clients {}, epochs {},noniid_method {},\
            isEnc {},HE_algo {},isBatch {},sparsification {}, client selection {},topk {}, enc_batch_size {}".format(
        device, args.lr,args.n_clients,args.epochs,args.noniid_method,args.enc,args.algorithm,args.isBatch,args.isSpars,args.isSelection,args.topk,args.enc_batch_size),args)

    try:
        run(args, kwargs_IPC, device)
    finally:
        if runtime_supervisor is not None:
            runtime_supervisor.stop()


if __name__ == '__main__':
    main()
