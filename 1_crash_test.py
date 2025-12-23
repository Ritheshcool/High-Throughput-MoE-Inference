import torch
import torch.nn as nn
import time



class HeavyExpert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # The FFN part of Transformer
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)

class NaiveMoETransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts):
        super().__init__()
        # 1. Self-Attention (The "Transformer" part)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        
        # 2. MoE Layer (The Heavy part)
        self.norm2 = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, num_experts)
        # NAIVE: We use ModuleList which forces ALL experts to live on the same device
        self.experts = nn.ModuleList([HeavyExpert(dim, hidden_dim) for _ in range(num_experts)])

    def forward(self, x):
        # A. Attention Section
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out) # Residual connection
        
        # B. MoE Section
        # Router decides
        gate_logits = self.gate(x)
        weights, selected_experts = torch.max(gate_logits, dim=-1)
        
        # We process token by token (slow but standard for simple impl)
        final_out = torch.zeros_like(x)
        
        # Naive loop: Just run the expert. 
        # Since self.experts is on GPU, this works... UNTIL we run out of memory.
        batch, seq, _ = x.shape
        x_flat = x.view(-1, x.shape[-1])
        out_flat = torch.zeros_like(x_flat)
        expert_indices = selected_experts.view(-1)
        
        for i, expert_idx in enumerate(expert_indices):
            expert = self.experts[expert_idx.item()]
            out_flat[i] = expert(x_flat[i].unsqueeze(0))
            
        return self.norm2(x + out_flat.view(batch, seq, -1))

# --- THE CRASH TEST ---

if __name__ == "__main__":
    # CONFIG: Make it BIG enough to crash 8GB
    DIM = 1024
    HIDDEN_DIM = 131072  # Massive hidden layer
    NUM_EXPERTS = 22   # ~12 GB Model Total
    
    print(f"--- ATTEMPTING NAIVE LOAD (Target: ~12GB on GPU) ---")
    
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("You need a GPU to fail this test!")
            
        print("Initializing Naive Transformer...")
        model = NaiveMoETransformerBlock(DIM, HIDDEN_DIM, NUM_EXPERTS)
        
        print("Moving to GPU... (Wait for the crash)")
        model.to('cuda') # <--- THIS IS THE MOMENT OF DEATH
        
        print("❌ FAILED TO CRASH? Your GPU has too much memory! Increase NUM_EXPERTS.")
        
    except RuntimeError as e:
        print("\n" + "="*40)
        print("✅ SUCCESS! WE HAVE A PROBLEM.")
        print("="*40)
        print(f"Error Caught: {e}")
        print("Context: The GPU tried to swallow the whole model and choked.")
        print("Solution: We need 'Smart Offloading'.")