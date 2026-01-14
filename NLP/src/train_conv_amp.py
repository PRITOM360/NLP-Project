import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
# AMP Imports
from torch.cuda.amp import GradScaler, autocast
import csv
from src.conv_vae import ConvVAE, vae_loss_function

def train_optimized(args):
    # Setup
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training with AMP on {device}")

    # Load Data
    data = np.load(args.data_path)
    if len(data.shape) == 3:
        data = np.expand_dims(data, axis=1) # (N, 1, H, W)
    
    dataset = TensorDataset(torch.FloatTensor(data))
    train_size = int(0.9 * len(dataset))
    val_ds, _ = random_split(dataset, [train_size, len(dataset) - train_size])
    
    # 1. LOWER BATCH SIZE here if needed
    train_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)

    # 2. SMALLER MODEL option
    # Reduce hidden_dims to [16, 32, 64] if still OOM
    model = ConvVAE(latent_dim=args.latent_dim, hidden_dims=args.hidden_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 3. INITIALIZE SCALER for Mixed Precision
    scaler = GradScaler()

    print(f"Starting training: Batch={args.batch_size}, Accum={args.accumulation_steps}")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        
        for i, batch in enumerate(train_loader):
            x = batch[0].to(device, non_blocking=True)
            
            # 4. AUTOCAST CONTEXT
            with autocast():
                recon_x, mu, logvar = model(x)
                # Loss computation is also inside autocast
                loss, _, _ = vae_loss_function(recon_x, x, mu, logvar)
                # Normalize loss by accumulation steps
                loss = loss / args.accumulation_steps

            # 5. SCALE LOSS & BACKWARD
            scaler.scale(loss).backward()
            
            # 6. STEP OPTIMIZER (only every N steps)
            if (i + 1) % args.accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            epoch_loss += loss.item() * args.accumulation_steps

        print(f"Epoch {epoch} Loss: {epoch_loss / len(train_loader):.4f}")
        
        # Memory Profiling (Optional: Run once to check)
        if epoch == 1:
            print_memory_stats()

def print_memory_stats():
    if torch.cuda.is_available():
        print("\n--- GPU Memory Stats ---")
        print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"Cached:    {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
        # torch.cuda.memory_summary() prints a very detailed table
        # print(torch.cuda.memory_summary())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/processed/audio_mel.npy")
    parser.add_argument("--checkpoint_dir", type=str, default="results/checkpoints")
    parser.add_argument("--batch_size", type=int, default=16) # Lower default
    parser.add_argument("--accumulation_steps", type=int, default=4) # Effective batch = 16 * 4 = 64
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    # Flexible architecture args
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[32, 64, 128, 256]) 
    
    args = parser.parse_args()
    train_optimized(args)
