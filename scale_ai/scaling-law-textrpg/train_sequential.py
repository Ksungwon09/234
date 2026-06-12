import os
import subprocess
import argparse
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='List of models to train')
    parser.add_argument('--max_iters', type=int, required=True, help='Target max iterations')
    parser.add_argument('--init_from', type=str, default='scratch', help='scratch or resume')
    args = parser.parse_args()

    for model in args.models:
        with open("current_training_model.txt", "w") as f:
            f.write(model)
            
        print(f"\n[{time.strftime('%H:%M:%S')}] ====== Starting sequential training for: {model.upper()} ======")
        cmd = f"python train.py --config config/train_{model}.py --init_from {args.init_from} --max_iters {args.max_iters}"
        
        print(f"Executing: {cmd}")
        process = subprocess.Popen(cmd, shell=True)
        process.wait()
        
        if process.returncode != 0:
            print(f"[{time.strftime('%H:%M:%S')}] Error: Training for {model} failed. Stopping sequence.")
            break
        print(f"[{time.strftime('%H:%M:%S')}] ====== Finished training for: {model.upper()} ======\n")
        
    if os.path.exists("current_training_model.txt"):
        os.remove("current_training_model.txt")

if __name__ == "__main__":
    main()
