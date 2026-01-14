import os
import argparse
import yaml
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import optuna
import subprocess

# Import model and loss
from src.vae import BasicVAE
from src.beta_cvae import beta_vae_loss_function

def get_git_revision_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except:
        return "Unknown (Git not initialized)"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Objective:
    def __init__(self, data_path, device, n_epochs=10):
        self.data_path = data_path
        self.device = device
        self.n_epochs = n_epochs
        
        # Load Data once
        data = np.load(data_path)
        if len(data.shape) > 2:
            data = data.reshape(data.shape[0], -1)
        self.data_tensor = torch.FloatTensor(data)
        
        # Split
        dataset = TensorDataset(self.data_tensor)
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        self.train_ds, self.val_ds = random_split(dataset, [train_size, val_size])

    def __call__(self, trial):
        # 1. Sample Hyperparameters
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
        latent_dim = trial.suggest_categorical("latent_dim", [16, 32, 64, 128])
        beta = trial.suggest_float("beta", 0.5, 5.0) # For Beta-VAE
        
        # 2. Setup Training
        train_loader = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True)
        # For validation, we just need the full val set to extract latents
        val_loader = DataLoader(self.val_ds, batch_size=batch_size, shuffle=False)
        
        input_dim = self.data_tensor.shape[1]
        model = BasicVAE(input_dim=input_dim, latent_dim=latent_dim).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # 3. Training Loop (Short)
        model.train()
        for epoch in range(self.n_epochs):
            for batch in train_loader:
                x = batch[0].to(self.device)
                optimizer.zero_grad()
                recon_x, mu, logvar = model(x)
                loss, _, _ = beta_vae_loss_function(recon_x, x, mu, logvar, beta=beta)
                loss.backward()
                optimizer.step()
                
            # Pruning (Optional: prune unpromising trials based on validation loss)
            # Here we skip standard pruning to focus on Clustering metric at the end
            
        # 4. Evaluation (Clustering Silhouette on Validation Set)
        model.eval()
        val_latents = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(self.device)
                mu, _ = model.encode(x)
                val_latents.append(mu.cpu().numpy())
                
        val_latents = np.concatenate(val_latents, axis=0)
        
        # Check for NaN
        if np.isnan(val_latents).any():
            return -1.0
            
        # Run Clustering
        try:
            kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
            labels = kmeans.fit_predict(val_latents)
            if len(set(labels)) < 2:
                return -1.0
            score = silhouette_score(val_latents, labels)
        except:
            score = -1.0
            
        return score

def main(args):
    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Optimization on {device}")
    
    # Git Hash
    git_hash = get_git_revision_hash()
    print(f"Git Commit: {git_hash}")
    
    # Optuna Study
    study = optuna.create_study(direction="maximize")
    objective = Objective(args.data_path, device, n_epochs=args.epochs_per_trial)
    
    print(f"Starting {args.n_trials} trials...")
    study.optimize(objective, n_trials=args.n_trials)
    
    print("\nBest trial:")
    trial = study.best_trial
    print(f"  Value (Silhouette): {trial.value:.4f}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
        
    # Save Best Config
    best_config = {
        "model": {
            "type": "beta_vae",
            "latent_dim": trial.params["latent_dim"]
        },
        "training": {
            "batch_size": trial.params["batch_size"],
            "learning_rate": trial.params["learning_rate"],
            "beta": trial.params["beta"],
            "epochs": 50, # Default for full training
            "seed": args.seed
        },
        "metadata": {
            "git_commit": git_hash,
            "optimization_metric": "silhouette_score",
            "best_metric_value": trial.value
        }
    }
    
    os.makedirs(os.path.dirname(args.output_config), exist_ok=True)
    with open(args.output_config, 'w') as f:
        yaml.dump(best_config, f, default_flow_style=False)
        
    print(f"\nBest config saved to {args.output_config}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to .npy data")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--epochs_per_trial", type=int, default=5, help="Epochs per trial for speed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_config", type=str, default="results/best_config.yaml")
    
    args = parser.parse_args()
    main(args)
