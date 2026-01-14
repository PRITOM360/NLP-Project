import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import csv
import yaml
from src.vae import BasicVAE, vae_loss_function

def load_data(data_path):
    """
    Loads .npy data. Flattens if it's 3D (e.g. Mel Spectrograms).
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = np.load(data_path)
    print(f"Loaded data shape: {data.shape}")
    
    # If 3D (N, Features, Time), flatten to (N, Features * Time) for Basic Linear VAE
    if len(data.shape) > 2:
        N = data.shape[0]
        data = data.reshape(N, -1)
        print(f"Flattens to: {data.shape}")
        
    return torch.FloatTensor(data)

def train(args):
    # Setup directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    # Load Data
    data = load_data(args.data_path)
    
    # Split Train/Val
    dataset = TensorDataset(data)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Initialize Model
    input_dim = data.shape[1]
    model = BasicVAE(input_dim=input_dim, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Logging
    log_file = os.path.join(args.checkpoint_dir, "training_log.csv")
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'train_recon', 'train_kld'])

    print(f"Starting training with params: {vars(args)}")
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_accum = 0
        recon_loss_accum = 0
        kld_loss_accum = 0
        
        for batch in train_loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            
            recon_x, mu, logvar = model(x)
            loss, recon, kld = vae_loss_function(recon_x, x, mu, logvar)
            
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
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                recon_x, mu, logvar = model(x)
                loss, _, _ = vae_loss_function(recon_x, x, mu, logvar)
                val_loss_accum += loss.item()
        
        avg_val_loss = val_loss_accum / len(val_loader) if len(val_loader) > 0 else 0

        print(f"Epoch {epoch}/{args.epochs} - Train Loss: {avg_train_loss:.4f} (Recon: {avg_recon:.1f}, KL: {avg_kld:.1f}) - Val Loss: {avg_val_loss:.4f}")

        # Log to CSV
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, avg_train_loss, avg_val_loss, avg_recon, avg_kld])

        # Save Best Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best_model.pt"))
            
        # Save Last Checkpoint
        if epoch % 10 == 0:
             torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f"model_epoch_{epoch}.pt"))

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # If config is provided, other args can be ignored or serve as overrides (here simplified to prefer CLI args if both exist, 
    # but we will just merge them).
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    
    # Optional CLI overrides
    parser.add_argument("--data_path", type=str, help="Path to .npy data file")
    parser.add_argument("--checkpoint_dir", type=str, default="results/checkpoints")
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    
    args = parser.parse_args()

    # Load from config if specified
    if args.config:
        config = load_config(args.config)
        # Update args with config values if they exist
        # We assume the config structure is flat or has specific keys we care about
        # To match the requested structure (model: ..., training: ..., data: ...) we parse accordingly.
        
        if 'data' in config and 'path' in config['data']:
             args.data_path = config['data']['path']
             
        if 'model' in config:
            if 'latent_dim' in config['model']: args.latent_dim = config['model']['latent_dim']
            
        if 'training' in config:
             if 'batch_size' in config['training']: args.batch_size = config['training']['batch_size']
             if 'epochs' in config['training']: args.epochs = config['training']['epochs']
             if 'learning_rate' in config['training']: args.lr = config['training']['learning_rate']
             if 'checkpoint_dir' in config['training']: args.checkpoint_dir = config['training']['checkpoint_dir']

    # Validation
    if not args.data_path:
        parser.error("data_path is required either via CLI --data_path or config file.")

    train(args)
