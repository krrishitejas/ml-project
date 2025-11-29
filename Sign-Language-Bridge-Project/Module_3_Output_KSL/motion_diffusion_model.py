import torch
import torch.nn as nn
import math



class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class MotionDiffusionModel(nn.Module):
    def __init__(self, input_dim=162, cond_dim=512, hidden_dim=512, num_layers=4, num_heads=8):
        """
        Transformer-based Motion Diffusion Model.
        Args:
            input_dim: Dimension of the motion vector (e.g., joints * 3).
            cond_dim: Dimension of the condition embedding (e.g., text/gloss embedding).
            hidden_dim: Internal dimension of the transformer.
        """
        super().__init__()
        self.input_dim = input_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Transformer Encoder (The "Brain" of the diffusion process)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, condition):
        """
        Predict noise from noisy motion x, timestep t, and condition (gloss).
        x: [Batch, Frames, Input_Dim]
        t: [Batch]
        condition: [Batch, Cond_Dim] (Global condition) or [Batch, Frames, Cond_Dim] (Seq condition)
        """
        B, F, D = x.shape
        
        # Embed inputs
        x_emb = self.input_proj(x) # [B, F, H]
        
        # Embed time
        t_emb = self.time_mlp(t) # [B, H]
        t_emb = t_emb.unsqueeze(1).expand(-1, F, -1) # [B, F, H]
        
        # Embed condition (assuming global condition for simplicity, e.g., sentence embedding)
        c_emb = self.cond_proj(condition) # [B, H]
        c_emb = c_emb.unsqueeze(1).expand(-1, F, -1) # [B, F, H]
        
        # Combine
        h = x_emb + t_emb + c_emb
        
        # Process with Transformer
        h = self.transformer(h)
        
        # Project back to motion space
        output = self.output_proj(h)
        return output

    def sample(self, condition, num_frames=60, device='cpu'):
        """
        Generate motion from condition using DDPM sampling (simplified).
        """
        self.eval()
        with torch.no_grad():
            # Start from pure noise
            x = torch.randn(1, num_frames, self.input_dim).to(device)
            
            # Mock diffusion loop (reverse process)
            # In a real implementation, we'd iterate from T down to 0
            for i in reversed(range(10)): 
                t = torch.tensor([i]).to(device)
                # Predict noise (epsilon)
                predicted_noise = self(x, t, condition)
                # Denoise (simplified update)
                x = x - 0.1 * predicted_noise 
                
        return x

if __name__ == "__main__":
    # Test the model
    input_dim = 162 # e.g., 54 joints * 3
    cond_dim = 512 # e.g., CLIP text embedding size
    model = MotionDiffusionModel(input_dim=input_dim, cond_dim=cond_dim)
    
    print("Motion Diffusion Model initialized.")
    
    # Dummy input
    batch_size = 1
    frames = 60
    x = torch.randn(batch_size, frames, input_dim)
    t = torch.randint(0, 1000, (batch_size,))
    condition = torch.randn(batch_size, cond_dim)
    
    output = model(x, t, condition)
    print(f"Forward pass output shape: {output.shape}")
    
    # Test sampling
    sample = model.sample(condition, num_frames=30)
    print(f"Sampled motion shape: {sample.shape}")
