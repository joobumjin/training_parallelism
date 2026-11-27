import os, sys
import argparse
import json

import torch.multiprocessing as mp

import utils
from techniques.standard import train_vgg16_cifar10
from techniques.ddp import train_vgg16_cifar10_ddp
from techniques.fsdp import train_vgg16_cifar10_fsdp
from techniques.model_parallel import train_vgg16_cifar10_model_parallel
from techniques.pipeline_parallel import train_vgg16_cifar10_pipeline_parallel
from correctness_test import check_weights_test, check_outputs_test

def get_arg_parser():
    parser = argparse.ArgumentParser(description="CS1390 Project 1: Parallelism Techniques")
    parser.add_argument(
        "parallelism", type=str,
        choices=["none", "ddp", "fsdp", "model", "pipeline"],
        default="none",
        help=(
            "Type of parallelism to use. Options are: "
            "'none' (no parallelism), "
            "'ddp' (Distributed Data Parallel), "
            "'fsdp' (Fully Sharded Data Parallel), "
            "'model' (Model Parallelism), "
            "'pipeline' (Pipeline Parallelism)."
        ),
    )
    parser.add_argument("--cores_per_worker", "-c", type=int, default=1,
                        help="Number of CPU cores to use per worker.")
    parser.add_argument("--num_workers", "-w", type=int, default=1, 
                        help="Number of distributed workers.")
    parser.add_argument("--num_batches", "-n", type=int, default=5, 
                        help="Number of batches to train for")
    parser.add_argument("--num_microbatches", "-m", type=int, default=2,
                        help="Number of microbatches to split each batch into (only for pipeline parallel)")
    parser.add_argument("--batch_size", "-b", type=int, default=32, 
                        help="The size of each batch to use when training")
    parser.add_argument("--learning_rate", "-l", type=float, default=0.001, 
                        help="The learning rate of the optimizer when training")
    parser.add_argument("--check_weights", action="store_true", 
                        help="Check whether the parallelized training results in identical weight updates to a non-parallelized PyTorch implementation.")
    parser.add_argument("--check_output", action="store_true",
                        help="Check whether the output of a single batch matches exactly with a non-parallelized PyTorch implementation.")
    return parser


if __name__ == "__main__":
    parser = get_arg_parser()
    args = parser.parse_args()
    mp.set_start_method("spawn")

    for path in ('./state_dicts', './saved_tensors'):
        if not os.path.exists(path):
            os.mkdir(path)
        else:
            utils.clear_dir(path)
    
    stats = None
    utils.seed_everything(1390)

    parallel_args = dict(
        world_size=args.num_workers,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        cores_per_rank=args.cores_per_worker,
        check_output=args.check_output
    )
    desc_str = (
        f"with {args.num_workers} worker{'s' if args.num_workers != 1 else ''}, "
        f"with {args.cores_per_worker} core{'s' if args.cores_per_worker != 1 else ''} per worker, "
        f"and {args.num_batches} batch{'es' if args.num_batches != 1 else ''}"
    ) 

    if args.parallelism == "ddp":
        print(f"Training with Distributed Data Parallel (DDP) "
              )
        stats = train_vgg16_cifar10_ddp(
            check_weights=args.check_weights,
            **parallel_args
        )
    elif args.parallelism == "fsdp":
        print("Training with Fully Sharded Data Parallel (FSDP) \n", desc_str)
        stats = train_vgg16_cifar10_fsdp(
            check_weights=args.check_weights,
            **parallel_args
        )
    elif args.parallelism == "model":
        print("Training with Model Parallelism ", desc_str)
        stats = train_vgg16_cifar10_model_parallel(
            cores_per_rank=args.cores_per_worker,
            **parallel_args
        )
    elif args.parallelism == "pipeline":
        print("Training with Pipeline Parallelism ", desc_str)
        stats = train_vgg16_cifar10_pipeline_parallel(
            num_microbatches=args.num_microbatches,
            **parallel_args
        )
    else:
        print("Training without parallelism")
        train_vgg16_cifar10(
            num_batches=args.num_batches, batch_size=args.batch_size, 
            learning_rate=args.learning_rate, verbose=True
        )
        sys.exit(0)

    # Perform correctness tests, if specified
    if args.check_weights and args.parallelism in ('ddp', 'fsdp'):
        print("\nTraining baseline model for weights correctness comparison...")
        model, _ = train_vgg16_cifar10(
            num_batches=args.num_batches, batch_size=args.batch_size*args.num_workers, 
            learning_rate=args.learning_rate
        )
        check_weights_test(model.state_dict(), './state_dicts')  
    if args.check_output:
        print("\nTraining baseline model for output correctness comparison...")
        if args.parallelism in ('ddp', 'fsdp'):
            _, baseline_output = train_vgg16_cifar10(
                num_batches=args.num_batches, batch_size=args.batch_size*args.num_workers, 
                learning_rate=args.learning_rate, remove_avg_pool=False
            )
        else:
            _, baseline_output = train_vgg16_cifar10(
                num_batches=args.num_batches, batch_size=args.batch_size, 
                learning_rate=args.learning_rate, remove_avg_pool=True
            )
        check_outputs_test(baseline_output, './saved_tensors', args.parallelism)

    # Process and save generated statistics
    stats[utils.NUM_WORKERS] = args.num_workers
    stats[utils.NUM_BATCHES] = args.num_batches
    stats[utils.BATCH_SIZE] = args.batch_size
    stats[utils.LEARNING_RATE] = args.learning_rate
    stats[utils.CORES_PER_WORKER] = args.cores_per_worker
    os.makedirs(utils.DATA_DIR, exist_ok=True)
    output_path = f"{utils.DATA_DIR}/stats_{args.parallelism}{args.num_workers}.json"
    with open(f"{utils.DATA_DIR}/stats_{args.parallelism}{args.num_workers}.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved statistics of this run to {output_path}")
