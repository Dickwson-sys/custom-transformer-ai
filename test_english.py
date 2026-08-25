import torch
from model import GPTConfig, GPT

# Set up device and load the saved checkpoint
device = 'cpu'
checkpoint = torch.load('checkpoint.pt', map_location=device)
model_args = checkpoint['model_args']

# Initialize the model and load the weights
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)
state_dict = checkpoint['model']
# Fix state dict naming if needed
unwanted_prefix = '_orig_mod.'
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
model.load_state_dict(state_dict)

model.eval()
model.to(device)

# Provide an English prompt to test
prompt = "Once upon a time" # You can change this to any English starting text!
print(f"Prompt: {prompt}\n" + "-"*40)

# Encode prompt (using simple character-level or whatever tokenizer your setup uses)
# Note: If your nanoGPT uses tiktoken, make sure to import it. 
# This assumes a basic encode/decode setup:
from pickle import load
# If you used tiktoken (standard for nanoGPT):
import tiktoken
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

x = torch.tensor(encode(prompt), dtype=torch.long, device=device)[None, ...]

# Generate text
with torch.no_grad():
    y = model.generate(x, max_new_tokens=100, temperature=0.8, top_k=200)
    print(decode(y[0].tolist()))