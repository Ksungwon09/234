"""
Sample from the trained models
"""
import os
import pickle
import argparse
import torch
from models.model import GPTConfig, GPT

parser = argparse.ArgumentParser(description="Sample from models")
parser.add_argument('--prompt', type=str, default="[SYSTEM] 깊은 숲속에 도달했습니다. 무기는 부러진 검뿐입니다. 당신의 다음 행동은?", help="Prompt to start generation")
parser.add_argument('--num_samples', type=int, default=1, help="number of samples to generate per model")
parser.add_argument('--max_new_tokens', type=int, default=50, help="number of tokens generated in each sample")
parser.add_argument('--temperature', type=float, default=0.8, help="1.0 = no change, < 1.0 = less random, > 1.0 = more random")
parser.add_argument('--top_k', type=int, default=10, help="retain only the top_k most likely tokens")
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
out_dir = 'weights'
dataset = 'textrpg'

# load meta
meta_path = os.path.join('data', dataset, 'meta.pkl')
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)
stoi, itos = meta['stoi'], meta['itos']
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

start_ids = encode(args.prompt)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

models = ['tiny', 'small', 'medium', 'large']

print(f"\n--- Prompt: {args.prompt} ---\n")

for m in models:
    ckpt_path = os.path.join(out_dir, f"{m}_ckpt.pt")
    if not os.path.exists(ckpt_path):
        print(f"Skipping {m} model (checkpoint not found)")
        continue
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    
    print(f"=== Model: {m.upper()} ===")
    with torch.no_grad():
        for k in range(args.num_samples):
            y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
            print(decode(y[0].tolist()))
    print("-" * 50)
