#!/bin/bash

# Function to check GPU memory and run a specific command if memory is freed
check_gpu_memory_and_run() {
    # Replace 'your_command_here' with the command you want to run
    COMMAND="python train.py -m gaps_style -c configs/ft_hifigan_style_small.json"

    # Check GPU memory usage
    GPU_MEMORY_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)

    # Set the threshold for free memory (in MB)
    MEMORY_THRESHOLD=14000

    if [ "$GPU_MEMORY_FREE" -ge "$MEMORY_THRESHOLD" ]; then
        echo "Sufficient GPU memory available: ${GPU_MEMORY_FREE}MB"
        echo "Running command: $COMMAND"
        $COMMAND
        return 0
    else
        echo "Not enough GPU memory available: ${GPU_MEMORY_FREE}MB"
        return 1
    fi
}

# Loop to check GPU memory every few seconds
while true; do
    check_gpu_memory_and_run
    if [ $? -eq 0 ]; then
        break
    fi
    sleep 300 
done