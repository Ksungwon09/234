# config/train_medium.py

out_dir = 'weights'
model_level = 'medium'
eval_interval = 50
eval_iters = 50
log_interval = 10

always_save_checkpoint = False

dataset = 'textrpg'
batch_size = 32
block_size = 256

n_layer = 6
n_head = 8
n_embd = 256
dropout = 0.0

learning_rate = 5e-4
max_iters = 3000
lr_decay_iters = 3000
min_lr = 5e-5
beta2 = 0.99
warmup_iters = 100

# data slicing limit (Scaling Law Exponent D)
max_tokens_to_train = 200000
