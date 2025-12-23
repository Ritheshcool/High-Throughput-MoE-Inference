import torch
import torch.nn as nn
import time
import psutil
import os

# --- 1. THE ARCHITECTURE ---

class HeavyExpert(nn.Module):
    """ The FFN (Feed-Forward Network) inside the Transformer """
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)

class SmartMoETransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts):
        super().__init__()
        # Standard Transformer Components (Always on GPU)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True).to('cuda')
        self.norm1 = nn.LayerNorm(dim).to('cuda')
        self.norm2 = nn.LayerNorm(dim).to('cuda')
        
        # MoE Router (Always on GPU)
        self.gate = nn.Linear(dim, num_experts).to('cuda')
        
        # EXPERTS (The Problem Children): Keep in System RAM
        self.experts = []
        self.num_experts = num_experts
        
        print(f"  > Building {num_experts} Experts in Host RAM...")
        for i in range(num_experts):
            expert = HeavyExpert(dim, hidden_dim)
            # Pin Memory for fast PCIe transfer
            for param in expert.parameters():
                param.requires_grad = False
                param.data = param.data.pin_memory()
            self.experts.append(expert)

    def forward(self, x):
        # x is [batch, seq, dim] on GPU
        
        # --- PART A: STANDARD ATTENTION ---
        # This is fast and fits in memory easily
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # --- PART B: SMART MoE OFFLOADING ---
        # 1. Route
        gate_logits = self.gate(x)
        weights, selected_experts = torch.max(gate_logits, dim=-1)
        
        x_flat = x.view(-1, x.shape[-1])
        final_out = torch.zeros_like(x_flat)
        
        # 2. Group tokens by Expert (Batching)
        # Instead of 1-by-1, we find everyone who needs Expert #5 and process them together
        unique_experts = torch.unique(selected_experts)
        
        for expert_idx in unique_experts:
            idx = expert_idx.item()
            
            # Identify tokens for this expert
            mask = (selected_experts.view(-1) == idx)
            if not mask.any(): continue
            
            # --- THE MAGIC: JUST-IN-TIME TRANSFER ---
            # Fetch expert from RAM -> GPU
            expert = self.experts[idx]
            expert.to('cuda', non_blocking=True)
            
            # Compute
            tokens = x_flat[mask]
            out = expert(tokens)
            final_out[mask] = out
            
            # Evict (Send back to CPU void)
            expert.to('cpu', non_blocking=True)
            
        # Residual connection & Norm
        output = self.norm2(x + final_out.view(x.shape))
        return output

# --- 2. THE DEMONSTRATION ---

if __name__ == "__main__":
    # CONFIG: MUST MATCH THE CRASH TEST
    DIM = 1024
    HIDDEN_DIM = 65536 
    NUM_EXPERTS = 22
    
    print("--- STARTING SMART INFERENCE ENGINE ---")
    
    # Check RAM usage before
    process = psutil.Process(os.getpid())
    print(f"Initial RAM: {process.memory_info().rss / 1024**3:.2f} GB")
    
    # Initialize
    start_init = time.time()
    model = SmartMoETransformerBlock(DIM, HIDDEN_DIM, NUM_EXPERTS)
    print(f"Model Built in {time.time() - start_init:.2f}s")
    print(f"RAM Usage (Experts Loaded): {process.memory_info().rss / 1024**3:.2f} GB")
    
    # Dummy Input
    x = torch.randn(4, 32, DIM).to('cuda')
    
    print("\nRunning Forward Pass (Watch GPU Memory staying low!)...")
    start_time = time.time()
    
    with torch.no_grad():
        output = model(x)
        
    print(f"\n✅ SUCCESS! Output Shape: {output.shape}")
    print(f"Time Taken: {time.time() - start_time:.2f}s")
    print("You successfully ran a Transformer larger than your GPU.")