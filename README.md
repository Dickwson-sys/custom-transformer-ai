# Custom Transformer Language Model from Scratch

A 163M parameter causal transformer language model built entirely from scratch using PyTorch and custom memory-mapped token datasets (~1.6B tokens). This project implements core modern deep learning architecture components, including multi-head self-attention, layer normalization, and optimized training/inference loops.

## 🚀 Features
* **Custom Architecture:** Built from scratch adhering to standard decoder-only transformer design principles (nanoGPT style).
* **Memory-Mapped Data Pipelines:** Efficient token processing and dataset loading for large corpora (~1.6 billion tokens).
* **Training & Validation Loops:** Implemented loss convergence tracking, validation metrics, and checkpoint saving/resuming mechanisms.

## 🛠️ Tech Stack
* **Language:** Python
* **Framework:** PyTorch
* **Data Processing:** NumPy, Tiktoken

## 📂 Project Structure
* `model.py` - Transformer architecture definition (attention blocks, embeddings, positional encoding).
* `train.py` - Main training loop, loss computation, and checkpoint manager.
* `prepare.py` - Tokenization and dataset preparation scripts.
* `generate.py` - Text generation script using the trained model checkpoints.

## 💻 How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/Dickwson-sys/custom-transformer-ai.git](https://github.com/Dickwson-sys/custom-transformer-ai.git)
   cd custom-transformer-ai