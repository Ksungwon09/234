# config/train_small.py

out_dir = 'weights'
model_level = 'small'
eval_interval = 50
eval_iters = 50
log_interval = 10

always_save_checkpoint = False

dataset = 'textrpg'
batch_size = 32
block_size = 128

n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.0

learning_rate = 1e-3
max_iters = 2000
lr_decay_iters = 2000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

# data slicing limit (Scaling Law Exponent D)
max_tokens_to_train = 50000
