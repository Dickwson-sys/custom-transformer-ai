import os
import tiktoken
import numpy as np

DATA_PATH = "data/input.txt"
BIN_PATH = "data/train.bin"
CHUNK_SIZE = 1024 * 1024  # Process 1MB of text at a time

enc = tiktoken.get_encoding("gpt2")

print(f"Opening {DATA_PATH} for chunked processing...")

total_tokens = 0
# Open the binary file in write mode
with open(BIN_PATH, "wb") as bin_file:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            
            # Encode chunk to tokens
            tokens = enc.encode(chunk)
            arr = np.array(tokens, dtype=np.uint16)
            
            # Write directly to the binary file on disk
            bin_file.write(arr.tobytes())
            total_tokens += len(arr)
            print(f"Processed and saved chunk... Total tokens so far: {total_tokens:,}", end="\r")

print(f"\nDone! Binary dataset ready with {total_tokens:,} tokens saved to {BIN_PATH}.")