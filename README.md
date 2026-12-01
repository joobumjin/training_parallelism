# Training Parallelization

This project looks to get under the hood of training and inference parallelization techniques on multiple device setups.

In particular, I take a look at
- Distributed Data Parallel (DDP)
- FSDP (Fully Sharded Data Parallel)
- Model Parallel
- Pipeline Parallel

Everything is built using `torch.multiprocessing` and NCCL ops in `torch.distributed`!

You can run code through `train.py` and check it out, though you will need a machine with multiple GPUs to get things running in most part.

The goal of this project was to really get comfortable with distributed operations in torch, through working with concepts like sharded tensors, reduction patterns, and cross GPU communication.

This is a proof of concept, and not really meant to achieve peak performance. I use a small VGG model to make things simple.

## Codebase

### `techniques/`

The parallelization techniques are all found inside the `techniques/` directory.

#### `standard.py`

This just implements a vanilla, single device forward pass.

#### `ddp.py`

This implements DDP. Every device gets a copy of the device, and a DataLoader with a distributed sampler. A batch, split across multiple devices, gets output preds, losses, and gradients. The grads are averaged to get the final gradient for that training step.


#### `fsdp.py`

This implements FSDP. The key memory footprint gain over DDP would normally be that each device doesn't need to store every fully materialized parameter (duplicating the model across multiple devices); instead, full params are only loaded in groups of layers. 

However, as a proof of concept, this makes a big simplification by allocating space the full model on each device. During forward pass, shards are gathered and stored on each device. During backwards pass, the materialized full parameters are then used directly from device memory to compute gradients, though only the shard is stored and applied. Thus, each device only really keeps its own shards up to date after a backwards pass. 

#### `model_parallel.py`

This implements model parallelism. It splits groups of layers across multiple devices to allow for training on large models.

Batches are processed in groups of layers at a time, and GPUs pass forward partial forward passes or backwards partial upstream gradients.

#### `pipeine_parallel.py`

This implements pipeline parallelism. The concept is similar to model parallelism, but recognizes the downtime where certain devices are waiting for downstream inference calculations or upstream gradients - this time can be used to process a different batch!



