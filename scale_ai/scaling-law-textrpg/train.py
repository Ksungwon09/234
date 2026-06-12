"""
This training script can be run to train a GPT model.
Example: python train.py --config config/train_tiny.py
"""

import os
import time
import math
import pickle
import json
import argparse
import numpy as np
import torch
import wandb
from models.model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'weights'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = False # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume'
# wandb logging
wandb_log = False # disabled by default
wandb_project = 'scaling-law-textrpg'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# data
dataset = 'textrpg'
gradient_accumulation_steps = 1 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
max_tokens_to_train = None # Data slicing for scaling law
# model
model_level = 'base'
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# system
device = 'cuda' if torch.cuda.is_available() else 'cpu' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = False # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str, type(None)))]

# CLI configuration override
parser = argparse.ArgumentParser(description="Train GPT")
parser.add_argument('--config', type=str, help="path to config file (e.g. config/train_tiny.py)")
parser.add_argument('--init_from', type=str, default='', help="scratch or resume")
parser.add_argument('--max_iters', type=int, default=None, help="override max iterations")
args = parser.parse_args()

if args.config:
    print(f"Overriding config from {args.config}:")
    with open(args.config, encoding='utf-8') as f:
        exec(f.read(), globals())

if args.init_from:
    init_from = args.init_from
if args.max_iters is not None:
    max_iters = args.max_iters

config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

# determine target batch size and micro batch size based on VRAM heuristics
# for simplicity, we fix batch_size as requested by config and auto-calc gradient_accumulation
target_batch_size = batch_size
# Simple heuristic: if block_size * n_embd > 100000, we might need smaller micro-batch
micro_batch_size = target_batch_size
if model_level == 'large':
    micro_batch_size = max(1, target_batch_size // 4)
elif model_level == 'medium':
    micro_batch_size = max(1, target_batch_size // 2)

gradient_accumulation_steps = target_batch_size // micro_batch_size
batch_size = micro_batch_size

print(f"Model Level: {model_level}")
print(f"Target Batch Size: {target_batch_size}")
print(f"Micro Batch Size: {micro_batch_size}")
print(f"Gradient Accumulation Steps: {gradient_accumulation_steps}")

# various inits, derived attributes, I/O setup
wandb_run_name = f"{model_level}_run"
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = torch.autocast(device_type=device_type, dtype=ptdtype) if device_type == 'cuda' else torch.autocast(device_type=device_type, dtype=torch.float32, enabled=False)

# poor man's data loader
data_dir = os.path.join('data', dataset)
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

# Data Slicing Logic for Scaling Law
if max_tokens_to_train is not None:
    print(f"Slicing train data to first {max_tokens_to_train} tokens out of {len(train_data)}")
    train_data = train_data[:max_tokens_to_train]
    val_data = val_data[:max_tokens_to_train // 10] # Scale val data down accordingly

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# init these up here, can override if init_from='resume'
iter_num = 0
best_val_loss = 1e9

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout)
if init_from == 'scratch':
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    
    # Clear old logs
    m_file = os.path.join(out_dir, f"{model_level}_metrics.jsonl")
    e_file = os.path.join(out_dir, f"{model_level}_eval.jsonl")
    if os.path.exists(m_file): os.remove(m_file)
    if os.path.exists(e_file): os.remove(e_file)
    
elif init_from == 'resume':
    ckpt_path = os.path.join(out_dir, f"{model_level}_ckpt.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint {ckpt_path} not found! Falling back to scratch.")
        init_from = 'scratch'
        model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        m_file = os.path.join(out_dir, f"{model_level}_metrics.jsonl")
        e_file = os.path.join(out_dir, f"{model_level}_eval.jsonl")
        if os.path.exists(m_file): os.remove(m_file)
        if os.path.exists(e_file): os.remove(e_file)
    else:
        print(f"Resuming training from {out_dir}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        checkpoint_model_args = checkpoint['model_args']
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = checkpoint_model_args[k]
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        unwanted_prefix = '_orig_mod.'
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']

# crop down the model block size if desired
if block_size < model.config.block_size:
    print(f"Cropping block size from {model.config.block_size} to {block_size}")
    model.crop_block_size(block_size)

model.to(device)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(beta1, beta2), weight_decay=weight_decay)

if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# logging
if wandb_log:
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
raw_model = model

print(f"Starting training loop...")
tokens_seen = 0
while True:
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "tokens_seen": tokens_seen
            })
        
        with open(os.path.join(out_dir, f"{model_level}_eval.jsonl"), "a") as f:
            f.write(json.dumps({"iter": iter_num, "train_loss": losses['train'].item(), "val_loss": losses['val'].item()}) + "\n")
            
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, f"{model_level}_ckpt.pt"))
    
    if iter_num == 0 and eval_only:
        break

    # forward backward update
    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss
        
        X, Y = get_batch('train')
        scaler.scale(loss).backward()
        tokens_seen += target_batch_size * block_size
        
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        lossf = loss.item() * gradient_accumulation_steps
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, lr {lr:.6f}")
        with open(os.path.join(out_dir, f"{model_level}_metrics.jsonl"), "a") as f:
            f.write(json.dumps({"iter": iter_num, "loss": lossf, "lr": lr}) + "\n")

    iter_num += 1
    local_iter_num += 1

    if iter_num > max_iters:
        break
