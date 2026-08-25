"""
Generate text from your trained model.

Usage:
    python generate.py "Once upon a time"
"""

import sys
import torch
from model import GPT

CHECKPOINT_PATH = "checkpoint.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

state_dict = ckpt["model_state"]
cfg = ckpt["config"]

# Initialize model using direct arguments matching your config
model = GPT(
    ckpt["vocab_size"], 
    cfg["n_embd"], 
    cfg["n_head"], 
    cfg["n_layer"],
    cfg["block_size"], 
    cfg["dropout"],
).to(device)

# Clean up state dict keys if needed
unwanted_prefix = '_orig_mod.'
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()

# Character-level encoding setup
chars = "\n !\"&'(),-.0123456789:;=?ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz"
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

encode = lambda s: [stoi.get(c, 0) for c in s]
decode = lambda l: ''.join([itos.get(i, '') for i in l])

prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
print(f"Prompt: {prompt}\n" + "-"*40)

x = torch.tensor(encode(prompt), dtype=torch.long, device=device)[None, ...]

with torch.no_grad():
    y = model.generate(x, max_new_tokens=300, temperature=0.8, top_k=200)
    print(decode(y[0].tolist()))