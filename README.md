# Your AI, Built From Scratch

This is a real transformer language model — the same core architecture
(attention + transformer blocks) behind GPT, Claude, and Gemini — just
much smaller, and trained by you, from random weights, on your own data.

## What's here
- `model.py` — the actual neural network architecture
- `train.py` — trains the model, and **resumes automatically** from your
  last checkpoint so training is cumulative
- `generate.py` — generate text from your trained model
- `data/input.txt` — your training text (currently a Shakespeare sample —
  replace or append to this with your own data)
- `checkpoint.pt` — created after your first training run; this is your
  model's "brain" so far

## How to grow it "bit by bit"
1. Add more text to `data/input.txt` (append, don't just replace — more
   data almost always helps more than more training steps on the same data)
2. Run `python3 train.py` again
3. It automatically loads `checkpoint.pt`, continues from the last step,
   and saves an updated checkpoint
4. Repeat whenever you have more data

Each run trains for `steps_this_run` steps (set in `train.py`, default 500).
Increase this once you're running on a real GPU instead of a laptop CPU.

## Try it
```bash
pip install torch
python3 train.py                    # train / resume
python3 generate.py "ROMEO:"        # generate text from your model
```

## Honest expectations
With the default settings (~825K parameters, character-level, small
Shakespeare-sized corpus), this will **not** produce coherent, useful
text — it'll produce English-shaped gibberish that slowly gets more
word-like and structured the more you train it. That's normal and expected
at this scale. Real usefulness (coherent sentences, following instructions,
holding a conversation) requires:
- Millions to billions of parameters (this is set to ~825K)
- Gigabytes to terabytes of training data (this has ~1MB)
- Much more compute than a CPU can give you in reasonable time

This project is genuinely useful for:
- Understanding exactly how a language model is built and trained
- Watching loss go down and output quality improve as you add data
- A real foundation you can scale up (more layers, more data, a GPU)

It is not a shortcut to a ChatGPT-competitor. If you want something
**useful** for a real task with limited data/budget, fine-tuning an
existing open-weight model (Llama, Mistral, Qwen) with LoRA will get you
much further, much faster — ask me and I'll set that up too.

## Scaling up when you're ready
In `train.py`, these are the main knobs:
- `n_embd`, `n_head`, `n_layer` — make the model bigger (more capacity)
- `block_size` — how much context it can see at once
- `steps_this_run` — how long each training session runs
- Swap in a GPU (Colab, RunPod, Lambda Labs) to train 10-100x faster

Bigger model + more data + more compute = closer to real usefulness.
There's no way around needing more of all three eventually.
