python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 2 --check_output
python3 train.py pipeline --num_batches 2 --num_workers 2 --learning_rate 1e-2 --batch_size 32 --check_output
python3 train.py pipeline --num_batches 2 --num_workers 2 --learning_rate 1e-2 --batch_size 32 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 4 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 4 --check_output
python3 train.py pipeline --num_batches 1 --num_workers 2 --learning_rate 1e-2 --batch_size 4 --check_output
python3 train.py pipeline --num_batches 2 --num_workers 2 --learning_rate 1e-2 --batch_size 32 --check_output
python3 train.py pipeline --num_batches 2 --num_workers 2 --learning_rate 1e-2 --batch_size 32 --check_output
python3 train.py pipeline --num_workers 3
python3 plot.py timeline pipeline=3 --output graphs/pipeline_timeline.png
python3 train.py --num_workers 1 pipeline
python3 train.py --num_workers 2 pipeline
python3 train.py --num_workers 3 pipeline
python3 plot.py throughput pipeline=1,pipeline=2,pipeline=3 --output graphs/pipeline_throughput_comparison.png
python3 train.py model --num_batches 2 --num_workers 2 --learning_rate 1e-3 --batch_size 32 --check_output
python3 train.py ddp --num_batches 2 --num_workers 2 --learning_rate 1e-3 --batch_size 32 --check_weights --check_output
python3 train.py ddp --num_batches 2 --num_workers 2 --learning_rate 1e-3 --batch_size 32 --check_weights --check_output
python3 train.py ddp --num_batches 2 --num_workers 4 --learning_rate 1e-3 --batch_size 32 --check_weights --check_output
python3 train.py ddp --num_batches 2 --num_workers 1 --learning_rate 1e-3 --batch_size 32 --check_weights --check_output
python3 train.py fsdp --num_workers 1
python3 train.py fsdp --num_workers 2
python3 train.py fsdp --num_workers 4
python3 train.py fsdp --num_workers 4
python3 plot.py throughput fsdp=1,fsdp=2,fsdp=4 --output graphs/fsdp_throughput_comparison.png
python3 plot.py throughput fsdp=1,fsdp=2,fsdp=4 --output graphs/fsdp_throughput_comparison.png
python3 train.py --num_workers 2 pipeline
exit
