import argparse
import os
import random
import shutil
import time
import warnings
from enum import Enum
import csv
import numpy as np
from datetime import datetime
import contextlib

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Subset
from time import sleep
try:
    import wandb
    wandb_installed = True
except ImportError:
    wandb_installed = False
import time, os
def check_injection_status():
    cuda_injection_path = os.getenv("CUDA_INJECTION64_PATH")
    if cuda_injection_path:
        return "INJECTION_ON"
    else:
        return "INJECTION_OFF"

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('data', metavar='DIR', nargs='?', default='imagenet',
                    help='path to dataset (default: imagenet)')
parser.add_argument('--dataset', default='imagenet', choices=['imagenet', 'cifar10', 'cifar100', 'imagenette'],
                    help='dataset to use (default: imagenet). imagenette: 10-class ImageNet subset, auto-downloaded')
parser.add_argument('--data-dir', default='./data', type=str,
                    help='directory to download dataset (for cifar10/cifar100)')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet152',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet18)')
parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--epochs', default=90, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--iter', default=100, type=int, metavar='N',
                    help='number of iterations per epoch')
parser.add_argument('--lr', '--learning-rate', default=0.1, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--pretrained', dest='pretrained', action='store_true',
                    help='use pre-trained model')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs. This is the '
                         'fastest way to use PyTorch for either single node or '
                         'multi node data parallel training')
parser.add_argument('--inference', action='store_true',
                    help='skip training and run inference only (requires --resume or --pretrained)')
parser.add_argument('--dummy', action='store_true', help="use fake data to benchmark")
parser.add_argument(
    '--dummy-constant',
    action='store_true',
    help=(
        "Use constant dummy inputs/labels (still dummy) so the model can overfit and loss should decrease. "
        "Useful to verify backprop/optimizer are working."
    ),
)
parser.add_argument(
    '--dummy-label',
    default=0,
    type=int,
    help="Class label to use with --dummy-constant (default: 0).",
)
parser.add_argument('--csv-output', type=str, help='CSV output file path (optional)')
parser.add_argument('--logging-steps', default=100, type=int, 
                    help='Log training metrics to CSV every X iterations (default: 100)')
parser.add_argument(
    '--precision',
    default='fp32',
    choices=['fp32', 'fp16', 'bf16'],
    help="Computation precision: fp32 (default), fp16, or bf16 (via autocast).",
)
parser.add_argument(
    '--debug-update',
    action='store_true',
    help="Print gradient norm and parameter update norm periodically to confirm training is progressing.",
)
parser.add_argument(
    '--debug-update-steps',
    default=5,
    type=int,
    help="How many initial iterations to print --debug-update info for (default: 5).",
)

best_acc1 = 0


# Imagenette label (0-9) → ImageNet class index mapping
# Classes: tench, English springer, cassette player, chain saw, church,
#          French horn, garbage truck, gas pump, golf ball, parachute
IMAGENETTE_TO_IMAGENET = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]


class RemapLabelDataset(torch.utils.data.Dataset):
    """Wraps a dataset and remaps integer labels via a lookup list."""
    def __init__(self, dataset, label_map):
        self.dataset = dataset
        self.label_map = label_map

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img, self.label_map[label]


class ConstantDummyDataset(torch.utils.data.Dataset):
    """Constant images + constant labels (dummy) to allow quick overfitting for sanity-checks."""

    def __init__(self, length: int, label: int = 0, image_shape: tuple[int, int, int] = (3, 224, 224), seed: int = 0):
        super().__init__()
        self.length = int(length)
        self.label = int(label)
        g = torch.Generator()
        g.manual_seed(int(seed))
        # Fixed non-trivial pattern (not all zeros) so gradients flow.
        self.image = torch.rand(image_shape, generator=g, dtype=torch.float32)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        return self.image, self.label


def main():
    args = parser.parse_args()

    # Print CUDA MPS pinned memory limit env at startup (for debugging).
    print(
        "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT={}".format(
            os.environ.get("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", "<UNSET>")
        ),
        flush=True,
    )
    
    # CSV 출력 경로 설정 (argument로 지정되지 않으면 자동 생성)
    csv_output_path = args.csv_output
    if not csv_output_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_output_path = f"resnet_train_{timestamp}.csv"
    
    # 디렉토리가 지정된 경우 파일명이 없으면 기본 파일명 사용
    if csv_output_path and os.path.isdir(csv_output_path):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_output_path = os.path.join(csv_output_path, f"resnet_train_{timestamp}.csv")
    
    # 디렉토리가 없으면 생성
    if csv_output_path:
        output_dir = os.path.dirname(csv_output_path)
        if output_dir and not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
                print(f"Created output directory: {output_dir}")
            except Exception as e:
                print(f"Warning: Failed to create output directory {output_dir}: {e}")
                # 현재 디렉토리에 저장하도록 fallback
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_output_path = f"resnet_train_{timestamp}.csv"

    # Wandb initialization with name
    if wandb_installed:
        wandb.init(name=f"{args.batch_size}_{check_injection_status()}")
        wandb.config.update(args)
        wandb.config.update({"GROUP": f"{check_injection_status()}_{os.getenv('GPU', 'GPU')}_{args.batch_size}"})


    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    if torch.cuda.is_available():
        ngpus_per_node = torch.cuda.device_count()
        if ngpus_per_node == 1 and args.dist_backend == "nccl":
            warnings.warn("nccl backend >=2.5 requires GPU count>1, see https://github.com/NVIDIA/nccl/issues/103 perhaps use 'gloo'")
    else:
        ngpus_per_node = 1

    # CSV 경로를 args에 추가
    args.csv_output_path = csv_output_path
    
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    global best_acc1
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    # determine num_classes based on dataset
    if args.dataset == 'cifar10':
        num_classes = 10
    elif args.dataset == 'cifar100':
        num_classes = 100
    else:
        # imagenette uses ImageNet pretrained weights (1000 classes) with label remapping
        num_classes = 1000

    # create model
    if args.pretrained:
        print("=> using pre-trained model '{}'".format(args.arch))
        model = models.__dict__[args.arch](pretrained=True)
        # replace final fc layer if num_classes differs
        if num_classes != 1000 and hasattr(model, 'fc'):
            model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        print("=> creating model '{}' with num_classes={}".format(args.arch, num_classes))
        model = models.__dict__[args.arch](num_classes=num_classes)

    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        print('using CPU, this will be slow')
    elif args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if torch.cuda.is_available():
            if args.gpu is not None:
                torch.cuda.set_device(args.gpu)
                model.cuda(args.gpu)
                # When using a single GPU per process and per
                # DistributedDataParallel, we need to divide the batch size
                # ourselves based on the total number of GPUs of the current node.
                args.batch_size = int(args.batch_size / ngpus_per_node)
                args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
            else:
                model.cuda()
                # DistributedDataParallel will divide and allocate batch_size to all
                # available GPUs if device_ids are not set
                model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model = model.to(device)
    else:
        # DataParallel will divide and allocate batch_size to all available GPUs
        if args.arch.startswith('alexnet') or args.arch.startswith('vgg'):
            model.features = torch.nn.DataParallel(model.features)
            model.cuda()
        else:
            model = torch.nn.DataParallel(model).cuda()

    if torch.cuda.is_available():
        if args.gpu:
            device = torch.device('cuda:{}'.format(args.gpu))
        else:
            device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # AMP scaler is only needed for fp16 on CUDA
    scaler = None
    if args.precision == "fp16" and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()
    # define loss function (criterion), optimizer, and learning rate scheduler
    criterion = nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    
    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            elif torch.cuda.is_available():
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_acc1 = checkpoint['best_acc1']
            if args.gpu is not None:
                # best_acc1 may be from a checkpoint from a different GPU
                best_acc1 = best_acc1.to(args.gpu)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))


    # Data loading code
    if args.dummy:
        print("=> Dummy data is used!")
        if args.dummy_constant:
            print("=> Dummy mode: constant inputs/labels (expect loss to decrease if training works)")
            # Ensure dataset is at least one batch.
            n_train = max(args.batch_size * 2, 512)
            n_val = max(args.batch_size * 2, 512)
            train_dataset = ConstantDummyDataset(n_train, label=args.dummy_label)
            val_dataset = ConstantDummyDataset(n_val, label=args.dummy_label)
        else:
            # NOTE: FakeData labels are essentially random; loss may not decrease even if backprop works.
            train_dataset = datasets.FakeData(1281167, (3, 224, 224), 1000, transforms.ToTensor())
            val_dataset = datasets.FakeData(50000, (3, 224, 224), 1000, transforms.ToTensor())
    elif args.dataset == 'imagenette':
        from torchvision.datasets import Imagenette
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
        print("=> downloading/loading Imagenette to {}".format(args.data_dir))
        train_dataset = RemapLabelDataset(
            Imagenette(args.data_dir, split='train', size='full', download=True, transform=train_transform),
            IMAGENETTE_TO_IMAGENET,
        )
        val_dataset = RemapLabelDataset(
            Imagenette(args.data_dir, split='val', size='full', download=True, transform=val_transform),
            IMAGENETTE_TO_IMAGENET,
        )
    elif args.dataset in ('cifar10', 'cifar100'):
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        train_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
        ds_cls = datasets.CIFAR10 if args.dataset == 'cifar10' else datasets.CIFAR100
        print("=> downloading/loading {} to {}".format(args.dataset, args.data_dir))
        train_dataset = ds_cls(args.data_dir, train=True, download=True, transform=train_transform)
        val_dataset   = ds_cls(args.data_dir, train=False, download=True, transform=val_transform)
    else:
        traindir = os.path.join(args.data, 'train')
        valdir = os.path.join(args.data, 'val')
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

        train_dataset = datasets.ImageFolder(
            traindir,
            transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))

        val_dataset = datasets.ImageFolder(
            valdir,
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=True)
    else:
        train_sampler = None
        val_sampler = None

    shuffle_train = (train_sampler is None)
    if args.dummy and args.dummy_constant and train_sampler is None:
        # Keep deterministic batches for overfit sanity checks.
        shuffle_train = False

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=shuffle_train,
        num_workers=8, pin_memory=True, sampler=train_sampler)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=val_sampler)

    if args.inference:
        print("=> inference mode: running validation only")
        acc1 = validate(val_loader, model, criterion, args)
        print("=> Inference result  Acc@1: {:.2f}%".format(float(acc1)))
        return

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        # train for one epoch
        start_time = time.time()
        train(train_loader, model, criterion, optimizer, epoch, device, args, scaler=scaler)
        epoch_time = time.time() - start_time

        if wandb_installed:
            wandb.log({"epoch": epoch, "epoch_time": epoch_time})

        scheduler.step()

        # remember best acc@1 and save checkpoint
        is_best = False
        best_acc1 = max(0, best_acc1)  # Dummy value since we skip validation

        if not args.multiprocessing_distributed or (args.multiprocessing_distributed
                and args.rank % ngpus_per_node == 0):
            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
                'optimizer' : optimizer.state_dict(),
                'scheduler' : scheduler.state_dict()
            }, is_best)


def train(train_loader, model, criterion, optimizer, epoch, device, args, scaler=None):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        args.iter,
        [batch_time, data_time, losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch))
    data_iter = iter(train_loader)  # Create an iterator from the data loader
    
    # CSV 파일 초기화 (메인 프로세스만)
    csv_file = None
    csv_writer = None
    should_log_csv = not args.multiprocessing_distributed or args.rank == 0
    
    if should_log_csv and hasattr(args, 'csv_output_path') and args.csv_output_path:
        try:
            csv_file = open(args.csv_output_path, 'w', newline='', encoding='utf-8')
            csv_writer = csv.writer(csv_file)
            # CSV 헤더 작성
            csv_writer.writerow([
                'timestamp', 'avg_time', 'std_time', 'cv_pct', 'min_time', 'max_time',
                'iteration', 'epoch',
            ])
            csv_file.flush()
            print(f"CSV output will be saved to: {args.csv_output_path}")
        except Exception as e:
            print(f"Warning: Failed to create CSV file {args.csv_output_path}: {e}")
            csv_file = None
            csv_writer = None
    # switch to train mode
    model.train()

    end = time.time()
    # 100번 반복마다 평균 시간을 계산하기 위한 변수 추가
    avg_time_counter = 0
    avg_time_sum = 0
    avg_time_sum_sq = 0.0
    avg_time_max = 0.0
    avg_time_min = float('inf')
    
    for i in range(args.iter):
        # measure data loading time
        data_time.update(time.time() - end)

        try:
            images, target = next(data_iter)  # Get the next batch
        except StopIteration:
            data_iter = iter(train_loader)  # Reinitialize the iterator if we reach the end
            images, target = next(data_iter)
        # move data to the same device as model
        images = images.to(device)
        target = target.to(device)

        # compute output
        if args.precision == "fp16":
            amp_dtype = torch.float16
        elif args.precision == "bf16":
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = None

        # Autocast on CUDA/CPU; skip on MPS (bfloat16/fp16 support varies)
        if amp_dtype is not None and device.type in ("cuda", "cpu"):
            autocast_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype)
        else:
            autocast_ctx = contextlib.nullcontext()

        with autocast_ctx:
            output = model(images)
            loss = criterion(output, target)
#
        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        do_debug = bool(args.debug_update and (i < args.debug_update_steps or (args.logging_steps > 0 and (i % args.logging_steps == 0))))

        # Pick a couple of parameters to track updates (cheap and robust signal that training is happening).
        if do_debug:
            tracked = []
            for name, p in model.named_parameters():
                if p is None or (not p.requires_grad):
                    continue
                if p.ndim >= 2:  # prefer weight matrices/conv kernels
                    tracked.append((name, p))
                if len(tracked) >= 2:
                    break
            if not tracked:
                # fallback: just take the first parameter
                p0 = next(model.parameters())
                tracked = [("param0", p0)]
            pre_params = [(n, p.detach().float().clone()) for (n, p) in tracked]
        else:
            pre_params = None

        if scaler is not None:
            scaler.scale(loss).backward()
            # If debugging, unscale so grad norms are meaningful.
            if do_debug:
                scaler.unscale_(optimizer)
        else:
            loss.backward()

        if do_debug:
            # Compute a lightweight grad norm over tracked params only.
            grad_sq = 0.0
            for (name, p) in tracked:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                grad_sq += float(g.norm(2).item() ** 2)
            grad_norm = (grad_sq ** 0.5) if grad_sq > 0 else 0.0

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if do_debug and pre_params is not None:
            # Compute parameter update norm (tracked params).
            upd = []
            for (name, p_before) in pre_params:
                p_after = dict(model.named_parameters())[name].detach().float()
                upd_norm = float((p_after - p_before).norm(2).item())
                upd.append((name, upd_norm))
            upd_str = ", ".join([f"{n} Δ={v:.3e}" for (n, v) in upd])
            if scaler is not None:
                scale = float(scaler.get_scale())
                print(f"[debug-update] iter={i+1} loss={loss.item():.6g} grad_norm(tracked)={grad_norm:.3e} scale={scale:.3g} {upd_str}", flush=True)
            else:
                print(f"[debug-update] iter={i+1} loss={loss.item():.6g} grad_norm(tracked)={grad_norm:.3e} {upd_str}", flush=True)

        # measure elapsed time
        torch.cuda.synchronize()
        iter_time = time.time() - end
        end = time.time()
        batch_time.update(iter_time)
        
        # 100번 반복마다 평균 시간 계산 및 출력
        avg_time_counter += 1
        avg_time_sum += iter_time
        avg_time_sum_sq += iter_time * iter_time
        if iter_time > avg_time_max:
            avg_time_max = iter_time
        if iter_time < avg_time_min:
            avg_time_min = iter_time

        if avg_time_counter == args.logging_steps:
            avg_time = avg_time_sum / args.logging_steps
            var = avg_time_sum_sq / args.logging_steps - avg_time * avg_time
            if var < 0:
                var = 0.0
            std_time = var ** 0.5
            cv_pct = (std_time / avg_time * 100.0) if avg_time > 0 else 0.0
            print(f"Average time for last {args.logging_steps} iterations: {avg_time:.6f} seconds  std={std_time:.6f}  CV={cv_pct:.1f}%  min={avg_time_min:.4f}  max={avg_time_max:.4f}")

            # CSV에 데이터 기록
            if csv_writer and should_log_csv:
                try:
                    current_timestamp = datetime.now().isoformat()
                    csv_writer.writerow([
                        current_timestamp,
                        f"{avg_time:.6f}",
                        f"{std_time:.6f}",
                        f"{cv_pct:.4f}",
                        f"{avg_time_min:.6f}",
                        f"{avg_time_max:.6f}",
                        i + 1,  # iteration
                        epoch + 1,  # epoch
                    ])
                    csv_file.flush()
                except Exception as e:
                    print(f"Warning: Failed to write to CSV: {e}")

            avg_time_counter = 0
            avg_time_sum = 0
            avg_time_sum_sq = 0
            avg_time_max = 0.0
            avg_time_min = float('inf')

        
        
        
        if i % args.print_freq == 0:
            progress.display(i + 1)
    
    # CSV 파일 닫기
    if csv_file and should_log_csv:
        try:
            csv_file.close()
            print(f"CSV training log saved to: {args.csv_output_path}")
        except Exception as e:
            print(f"Warning: Failed to close CSV file: {e}")


def validate(val_loader, model, criterion, args):

    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                if args.gpu is not None and torch.cuda.is_available():
                    images = images.cuda(args.gpu, non_blocking=True)
                if torch.backends.mps.is_available():
                    images = images.to('mps')
                    target = target.to('mps')
                if torch.cuda.is_available():
                    target = target.cuda(args.gpu, non_blocking=True)

                # compute output
                output = model(images)
                loss = criterion(output, target)

                # measure accuracy and record loss
                acc1, acc5 = accuracy(output, target, topk=(1, 5))
                losses.update(loss.item(), images.size(0))
                top1.update(acc1[0], images.size(0))
                top5.update(acc5[0], images.size(0))

                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                if i % args.print_freq == 0:
                    progress.display(i + 1)

    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(
        len(val_loader) + (args.distributed and (len(val_loader.sampler) * args.world_size < len(val_loader.dataset))),
        [batch_time, losses, top1, top5],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    run_validate(val_loader)
    if args.distributed:
        top1.all_reduce()
        top5.all_reduce()

    if args.distributed and (len(val_loader.sampler) * args.world_size < len(val_loader.dataset)):
        aux_val_dataset = Subset(val_loader.dataset,
                                 range(len(val_loader.sampler) * args.world_size, len(val_loader.dataset)))
        aux_val_loader = torch.utils.data.DataLoader(
            aux_val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=2, pin_memory=True)
        run_validate(aux_val_loader, len(val_loader))

    progress.display_summary()

    return top1.avg


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()

