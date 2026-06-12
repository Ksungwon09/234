# config/train_tiny.py

out_dir = 'weights'
model_level = 'tiny'
eval_interval = 50 # keep frequent because we'll overfit
eval_iters = 50
log_interval = 10

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

dataset = 'textrpg'
batch_size = 32
block_size = 64 # context of up to 64 previous characters

# baby GPT model :)
n_layer = 2
n_head = 2
n_embd = 64
dropout = 0.0

# learning rate
learning_rate = 1e-3 # with baby networks can afford to go a bit higher
max_iters = 1000
lr_decay_iters = 1000 # make equal to max_iters usually
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small
warmup_iters = 100 # not super necessary potentially

# data slicing limit (Scaling Law Exponent D)
max_tokens_to_train = 10000 
