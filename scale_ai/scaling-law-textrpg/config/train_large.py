# config/train_large.py

out_dir = 'weights'
model_level = 'large'
eval_interval = 50
eval_iters = 50
log_interval = 10

always_save_checkpoint = False

dataset = 'textrpg'
batch_size = 16 # smaller batch size to avoid OOM
block_size = 512

n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.0

learning_rate = 3e-4
max_iters = 5000
lr_decay_iters = 5000
min_lr = 3e-5
beta2 = 0.99
warmup_iters = 200

# data slicing limit (Scaling Law Exponent D)
max_tokens_to_train = 1000000
