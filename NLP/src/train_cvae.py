import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import csv
import torch.nn.functional as F
from src.beta_cvae import ConditionalVAE, beta_vae_loss_function

def train(args):
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CVAE on {device}")

    # Load Data
    data = np.load(args.data_path)
    if len(data.shape) > 2: data = data.reshape(data.shape[0], -1)
    
    # Load Labels (Conditions)
    # Assumes labels are integers [0, 1, 2...] stored in .npy
    labels = np.load(args.labels_path)
    
    # Create One-Hot Vectors
    n_conditions = len(np.unique(labels))
    print(f"Found {n_conditions} unique conditions.")
    
    labels_tensor = torch.LongTensor(labels)
    conditions_onehot = F.one_hot(labels_tensor, num_classes=n_conditions).float()
    data_tensor = torch.FloatTensor(data)
    
    # Ensure sizes match
    if len(data_tensor) != len(conditions_onehot):
        print(f"Error: Data {len(data_tensor)} != Labels {len(conditions_onehot)}")
        return

    dataset = TensorDataset(data_tensor, conditions_onehot)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ConditionalVAE(input_dim=data.shape[1], n_conditions=n_conditions, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0
        
        for x, c in train_loader:
            x, c = x.to(device), c.to(device)
            optimizer.zero_grad()
            
            recon_x, mu, logvar = model(x, c)
            loss, _, _ = beta_vae_loss_function(recon_x, x, mu, logvar, beta=args.beta)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch} - Train Loss: {avg_loss:.4f}")

        if epoch % 10 == 0:
             torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f"cvae_epoch_{epoch}.pt"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--labels_path", type=str, required=True, help="Path to integer labels .npy")
    parser.add_argument("--checkpoint_dir", type=str, default="results/checkpoints_cvae")
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    
    args = parser.parse_args()
    train(args)
