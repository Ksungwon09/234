import os
import sys

configs = {
'tiny': """out_dir = 'weights'
model_level = 'tiny'
eval_interval = 2
eval_iters = 2
log_interval = 1
always_save_checkpoint = True
dataset = 'textrpg'
batch_size = 4
block_size = 64
n_layer = 2
n_head = 2
n_embd = 64
dropout = 0.0
learning_rate = 1e-3
max_iters = 5
lr_decay_iters = 5
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 1
max_tokens_to_train = 10000
wandb_log = False""",
'small': """out_dir = 'weights'
model_level = 'small'
eval_interval = 2
eval_iters = 2
log_interval = 1
always_save_checkpoint = True
dataset = 'textrpg'
batch_size = 4
block_size = 128
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.0
learning_rate = 1e-3
max_iters = 5
lr_decay_iters = 5
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 1
max_tokens_to_train = 50000
wandb_log = False""",
'medium': """out_dir = 'weights'
model_level = 'medium'
eval_interval = 2
eval_iters = 2
log_interval = 1
always_save_checkpoint = True
dataset = 'textrpg'
batch_size = 4
block_size = 256
n_layer = 6
n_head = 8
n_embd = 256
dropout = 0.0
learning_rate = 5e-4
max_iters = 5
lr_decay_iters = 5
min_lr = 5e-5
beta2 = 0.99
warmup_iters = 1
max_tokens_to_train = 200000
wandb_log = False""",
'large': """out_dir = 'weights'
model_level = 'large'
eval_interval = 2
eval_iters = 2
log_interval = 1
always_save_checkpoint = True
dataset = 'textrpg'
batch_size = 4
block_size = 512
n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.0
learning_rate = 3e-4
max_iters = 5
lr_decay_iters = 5
min_lr = 3e-5
beta2 = 0.99
warmup_iters = 1
max_tokens_to_train = 1000000
wandb_log = False"""
}

# Write test configs
for k, v in configs.items():
    with open(f'config/test_{k}.py', 'w', encoding='utf-8') as f:
        f.write(v)
    
# Run train for each
for k in configs.keys():
    print(f"\n--- Training {k} model ---")
    ret = os.system(f'python train.py --config config/test_{k}.py')
    if ret != 0:
        print(f"Training failed for {k}")
        sys.exit(1)

# Plot
print("\n--- Plotting ---")
os.system('python utils/plot.py')

# Inference
print("\n--- Sampling ---")
os.system('python sample.py --prompt "[SYSTEM] 깊은 숲속에 도달했습니다."')

print("\nPipeline test complete.")
