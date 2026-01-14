import os
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision.transforms as T
import matplotlib.pyplot as plt
import csv
import yaml
from src.conv_vae import ConvVAE, vae_loss_function

# --- Data Augmentation Utilities ---
class SpectrogramAugment:
    def __init__(self):
        # Time masking and Frequency masking using Torchaudio or manually
        # Here we implement simple time shift and random noise
        pass

    def __call__(self, x):
        # x shape: (1, H, W)
        
        # 1. Random Time Shift (Cyclic Roll)
        if np.random.rand() < 0.5:
            shift = np.random.randint(0, x.shape[2])
            x = torch.roll(x, shifts=shift, dims=2)

        # 2. Gaussian Noise
        if np.random.rand() < 0.3:
            noise = torch.randn_like(x) * 0.05
            x = x + noise
            x = torch.clamp(x, 0, 1) # Keep in [0, 1]
            
        return x

def save_reconstruction_plot(real, recon, epoch, save_dir):
    """
    Saves a side-by-side comparison of real vs reconstructed spectrograms.
    """
    os.makedirs(save_dir, exist_ok=True)
    real = real.cpu().detach().numpy().squeeze()
    recon = recon.cpu().detach().numpy().squeeze()
    
    # Take first item in batch
    if len(real.shape) == 3: # (Batch, H, W)
        real = real[0]
        recon = recon[0]
        
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.title(f"Real (Epoch {epoch})")
    plt.imshow(real, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar()
    
    plt.subplot(1, 2, 2)
    plt.title(f"Reconstructed (Epoch {epoch})")
    plt.imshow(recon, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"recon_epoch_{epoch}.png"))
    plt.close()

def load_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = np.load(data_path)
    print(f"Loaded data shape: {data.shape}") # Expected (N, n_mels, Time)
    
    # ConvVAE expects (N, Channels, H, W) -> (N, 1, n_mels, Time)
    if len(data.shape) == 3:
        data = np.expand_dims(data, axis=1)
        
    return torch.FloatTensor(data)

def train(args):
    # Setup
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    recon_dir = os.path.join(args.checkpoint_dir, "..", "reconstructions")
    os.makedirs(recon_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ConvVAE on {device}")

    # Data
    data = load_data(args.data_path)
    
    # Dataset & Loader
    dataset = TensorDataset(data)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Augmentation
    augmenter = SpectrogramAugment()

    # Model
    # Assumes input channels=1. Latent dim from args.
    model = ConvVAE(in_channels=1, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Logging
    log_file = os.path.join(args.checkpoint_dir, "training_log_conv.csv")
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'train_recon', 'train_kld'])

    print(f"Starting training for {args.epochs} epochs...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_accum = 0
        recon_loss_accum = 0
        kld_loss_accum = 0
        
        for batch in train_loader:
            x = batch[0] # (N, 1, H, W)
            
            # Apply Augmentation
            x_aug = torch.stack([augmenter(img) for img in x])
            x_aug = x_aug.to(device)
            x = x.to(device) # Target is usually original (denoising VAE) or augmented (standard VAE)
            # Here let's use Augmented as input and target for standard VAE, 
            # or Augmented Input -> Clean Target for Denoising. 
            # Let's do standard VAE for now: input=target
            
            optimizer.zero_grad()
            
            recon_x, mu, logvar = model(x_aug)
            loss, recon, kld = vae_loss_function(recon_x, x_aug, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            train_loss_accum += loss.item()
            recon_loss_accum += recon.item()
            kld_loss_accum += kld.item()

        avg_train_loss = train_loss_accum / len(train_loader)
        avg_recon = recon_loss_accum / len(train_loader)
        avg_kld = kld_loss_accum / len(train_loader)

        # Validation
        model.eval()
        val_loss_accum = 0
        last_recon = None
        last_x = None
        
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                recon_x, mu, logvar = model(x)
                loss, _, _ = vae_loss_function(recon_x, x, mu, logvar)
                val_loss_accum += loss.item()
                
                # Keep last batch for visualization
                last_x = x
                last_recon = recon_x
        
        avg_val_loss = val_loss_accum / len(val_loader) if len(val_loader) > 0 else 0

        print(f"Epoch {epoch} - Train: {avg_train_loss:.4f} - Val: {avg_val_loss:.4f}")

        # Save Log
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, avg_train_loss, avg_val_loss, avg_recon, avg_kld])

        # Visualization (Every 5 epochs)
        if epoch % 5 == 0 and last_x is not None:
            save_reconstruction_plot(last_x, last_recon, epoch, recon_dir)
            
        # Checkpoint
        if epoch % 10 == 0:
             torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f"conv_vae_epoch_{epoch}.pt"))

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to YAML config")
    parser.add_argument("--data_path", type=str, help="Path to spectrogram .npy")
    parser.add_argument("--checkpoint_dir", type=str, default="results/checkpoints")
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)

    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
        if 'data' in config and 'spectrogram_path' in config['data']:
             args.data_path = config['data']['spectrogram_path']
        if 'model' in config and 'latent_dim' in config['model']:
             args.latent_dim = config['model']['latent_dim']
        if 'training' in config:
             if 'batch_size' in config['training']: args.batch_size = config['training']['batch_size']
             if 'epochs' in config['training']: args.epochs = config['training']['epochs']
             if 'learning_rate' in config['training']: args.lr = config['training']['learning_rate']
    
    if not args.data_path:
        parser.error("Data path required via --data_path or --config")
        
    train(args)
