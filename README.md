# High-Throughput MoE Inference Engine 🚀

**Running a 12GB+ Mixture-of-Experts Transformer on a standard 8GB Laptop GPU.**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange?logo=pytorch)
![Hardware](https://img.shields.io/badge/Hardware-NVIDIA_RTX_4060-green)

## 🛑 The Problem
I wanted to experiment with large-scale Mixture-of-Experts (MoE) models locally, but I hit a hardware wall. 
* **Model Config:** 22 Experts, 65,536 Hidden Dimension.
* **Total Size:** ~12 GB (Parameters + Overhead).
* **My Hardware:** NVIDIA RTX 4060 (8GB VRAM).

Attempting to load this model normally resulted in an immediate `CUDA out of memory` error, as the model was **150% larger** than my available GPU memory.

![Crash Test Failure](crash_error.jpeg)
*Evidence: The naive approach crashing instantly.*

## ⚡ The Solution: Dynamic Offloading
Instead of buying expensive hardware, I built a custom inference engine in PyTorch that treats System RAM as "Virtual VRAM."

### Key Engineering Features:
1.  **Pinned Memory Storage:** Experts are initialized in Host RAM using `pin_memory()`. This locks the data in physical RAM, enabling high-speed Direct Memory Access (DMA) transfers to the GPU.
2.  **Just-In-Time (JIT) Loading:** The model does not live on the GPU. During inference, the engine dynamically:
    * Identifies which experts are needed for the current batch.
    * Streams *only* those specific weights to the GPU.
    * Performs the computation.
    * Evicts the weights immediately to free VRAM.
3.  **Batching Optimization:** Tokens are grouped by expert assignment to minimize the number of PCIe bus transfers.

## 📊 Results
| Metric | Naive Approach | **My Engine** |
| :--- | :--- | :--- |
| **VRAM Usage** | 18GB+ (Crash) | **< 4GB (Stable)** |
| **System RAM** | Low | **High (23GB peak)** |
| **Inference Status** | Failed | **Success** |

![Performance Graph](performance_graph.jpeg)
*Visual Proof: The "Blue Mountain" shows massive System RAM usage (loading experts) while GPU VRAM (bottom graph) stays flat and efficient.*

## 🔧 How to Run
1. Clone the repo.
2. Run the crash test to verify hardware limits:
   ```bash
   python 1_crash_test.py
3. Run the smart inference engine:
   python 2_smart_transformer.py
