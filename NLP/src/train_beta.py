import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import csv
import yaml
from src.vae import BasicVAE
from src.beta_cvae import beta_vae_loss_function

def train(args):
    # Setup
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Beta-VAE (beta={args.beta}) on {device}")

    # Load Data
    data = np.load(args.data_path)
    if len(data.shape) > 2:
        data = data.reshape(data.shape[0], -1)
    data_tensor = torch.FloatTensor(data)
    
    # Dataset
    dataset = TensorDataset(data_tensor)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Model
    model = BasicVAE(input_dim=data.shape[1], latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Logging
    log_file = os.path.join(args.checkpoint_dir, "training_log_beta.csv")
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'train_recon', 'train_kld'])

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_accum = 0
        recon_accum = 0
        kld_accum = 0
        
        for batch in train_loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            
            recon_x, mu, logvar = model(x)
            # Use Beta-VAE Loss
            loss, recon, kld = beta_vae_loss_function(recon_x, x, mu, logvar, beta=args.beta)
            
            loss.backward()
            optimizer.step()
            
            train_loss_accum += loss.item()
            recon_accum += recon.item()
            kld_accum += kld.item()

        avg_train_loss = train_loss_accum / len(train_loader)
        avg_recon = recon_accum / len(train_loader)
        avg_kld = kld_accum / len(train_loader)

        # Validation
        model.eval()
        val_loss_accum = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                recon_x, mu, logvar = model(x)
                loss, _, _ = beta_vae_loss_function(recon_x, x, mu, logvar, beta=args.beta)
                val_loss_accum += loss.item()
        
        avg_val_loss = val_loss_accum / len(val_loader) if len(val_loader) > 0 else 0

        print(f"Epoch {epoch} - Loss: {avg_train_loss:.4f} (R:{avg_recon:.1f}, KL:{avg_kld:.1f}) - Val: {avg_val_loss:.4f}")
        
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, avg_train_loss, avg_val_loss, avg_recon, avg_kld])

        if epoch % 10 == 0:
             torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f"beta_vae_epoch_{epoch}.pt"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="results/checkpoints_beta")
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=4.0) # Configurable Beta
    
    args = parser.parse_args()
    train(args)
