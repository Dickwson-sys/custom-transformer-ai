"""
Train your own AI from scratch, using Tiktoken BPE tokenization.
Scaled up to ~100M parameter architecture with VRAM-optimized settings and safe timestamped backups.

Usage:
    python3 train.py
"""

import os
import time
import shutil
import torch
import tiktoken
import numpy as np
from model import GPT

# ---------------------------------------------------------------------------
# CONFIG - ~100M Parameter GPT-2 Small Architecture (Optimized for VRAM)
# ---------------------------------------------------------------------------
TRAIN_BIN_PATH = "data/train.bin"
CHECKPOINT_PATH = "checkpoint.pt"

block_size = 512      # reduced context length to save VRAM
n_embd = 768          # hidden dimension size (~163M parameters total)
n_head = 12           # attention heads
n_layer = 12          # deeper transformer blocks (depth)
dropout = 0.1

batch_size = 4        # reduced batch size to prevent OOM crashes
learning_rate = 3e-4
steps_this_run = 10000    # training for 10,000 steps this session
eval_interval = 200
eval_iters = 50

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

# ---------------------------------------------------------------------------
# LOAD BINARY DATASET VIA MEMORY MAPPING
# ---------------------------------------------------------------------------
if not os.path.exists(TRAIN_BIN_PATH):
    raise FileNotFoundError(
        f"Binary dataset not found at {TRAIN_BIN_PATH}. Run 'python prepare.py' first!"
    )

train_data = np.memmap(TRAIN_BIN_PATH, dtype=np.uint16, mode='r')
vocab_size = 50257 # GPT-2 tokenizer vocabulary size

print(f"Loaded memory-mapped dataset with {len(train_data):,} tokens.")

n = int(0.9 * len(train_data))
train_split = train_data[:n]
val_split = train_data[n:]

enc = tiktoken.get_encoding("gpt2")

def decode(l):
    return enc.decode(l)

def get_batch(split):
    d = train_split if split == "train" else val_split
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((d[i:i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((d[i + 1:i + 1 + block_size]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# LOAD OR CREATE MODEL
# ---------------------------------------------------------------------------
start_step = 0

if os.path.exists(CHECKPOINT_PATH):
    print(f"Found existing checkpoint at {CHECKPOINT_PATH} - checking architecture compatibility.")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

    if ckpt["vocab_size"] != vocab_size or ckpt.get("config", {}).get("n_embd") != n_embd:
        print(
            "WARNING: Architecture changed to 100M configuration. "
            "Starting a fresh model. Old checkpoint safely backed up with a timestamp."
        )
        if os.path.exists(CHECKPOINT_PATH):
            backup_name = f"checkpoint_{int(time.time())}.pt.bak"
            shutil.move(CHECKPOINT_PATH, backup_name)
            print(f"Old checkpoint preserved as {backup_name}")
            
        model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
    else:
        model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
        model.load_state_dict(ckpt["model_state"])
        start_step = ckpt["step"]
        print(f"Resuming from step {start_step:,}")
else:
    print("No checkpoint found - starting a brand new 100M model from scratch.")
    model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameter count: {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
if os.path.exists(CHECKPOINT_PATH):
    try:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    except Exception:
        pass

# ---------------------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------------------
print(f"\nTraining 100M model for {steps_this_run} steps this run...\n")
t0 = time.time()

for step in range(steps_this_run):
    global_step = start_step + step

    if step % eval_interval == 0 or step == steps_this_run - 1:
        losses = estimate_loss(model)
        print(
            f"step {global_step:6d} | train loss {losses['train']:.4f} "
            f"| val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

elapsed = time.time() - t0
final_step = start_step + steps_this_run
print(f"\nDone. Trained {steps_this_run} steps in {elapsed:.1f}s (total steps so far: {final_step:,})")

# ---------------------------------------------------------------------------
# SAVE CHECKPOINT
# ---------------------------------------------------------------------------
torch.save(
    {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": final_step,
        "vocab_size": vocab_size,
        "config": {
            "block_size": block_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
        },
    },
    CHECKPOINT_PATH,
)
print(f"Checkpoint saved to {CHECKPOINT_PATH}")

# ---------------------------------------------------------------------------
# QUICK SAMPLE
# ---------------------------------------------------------------------------
print("\n--- Sample output from the model right now ---\n")
context = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)
print(decode(out[0].tolist()))