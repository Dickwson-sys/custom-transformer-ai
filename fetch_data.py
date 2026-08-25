"""
Fetch up to 5 Billion total characters with robust item-level error handling
to prevent parquet generator crashes during network drops.
"""
from datasets import load_dataset
import os
import time

def is_high_quality_text(text):
    if len(text) < 200:
        return False
    words = text.split()
    if len(words) < 30:
        return False
    avg_word_length = sum(len(w) for w in words) / len(words)
    if avg_word_length < 3 or avg_word_length > 10:
        return False
    return True

current_length = 0
if os.path.exists("data/input.txt"):
    current_length = os.path.getsize("data/input.txt")
    print(f"Found existing data/input.txt with ~{current_length:,} characters already written.")

target_characters = 5_000_000_000  # 5 Billion target

print(f"Appending data to reach target of {target_characters:,} characters...")

with open("data/input.txt", "a", encoding="utf-8") as f:
    while current_length < target_characters:
        try:
            print("Initializing fresh dataset streams...")
            english_dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            code_dataset = load_dataset("transformersbook/codeparrot", split="train", streaming=True)
            
            english_iter = iter(english_dataset)
            code_iter = iter(code_dataset)
            
            while current_length < target_characters:
                # Safe English Fetch
                try:
                    for _ in range(5):
                        sample = next(english_iter)
                        text = sample.get("text", "").strip()
                        if is_high_quality_text(text):
                            f.write(text + "\n\n")
                            current_length += len(text)
                except (StopIteration, Exception):
                    # Catch stream/parquet glitches individually and break to re-initialize streams safely
                    break

                # Safe Python Code Fetch
                try:
                    for _ in range(2):
                        sample = next(code_iter)
                        code = sample.get("content", "").strip()
                        if len(code) > 150:
                            f.write(code + "\n\n")
                            current_length += len(code)
                except (StopIteration, Exception):
                    break
                    
                # Print progress every 100M characters
                if current_length % 100_000_000 < 200_000:
                    progress_mb = current_length / 1_000_000
                    print(f"Progress: {progress_mb:.0f}M / {target_characters // 1_000_000}M characters compiled...")
                    
        except Exception as e:
            print(f"Network hiccup caught ({e}). Reconnecting in 5 seconds...")
            time.sleep(5)
            continue

print(f"\nSuccess! Dataset successfully expanded to 5 billion characters in data/input.txt!")