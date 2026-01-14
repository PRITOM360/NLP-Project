import torch
import torch.nn as nn
import torch.nn.functional as F
from src.vae import BasicVAE

# --- Beta-VAE Loss ---
def beta_vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    """
    Computes Beta-VAE loss: Reconstruction + beta * KL Divergence
    """
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    # KL Divergence
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return (recon_loss + beta * kld_loss) / x.size(0), recon_loss / x.size(0), kld_loss / x.size(0)

# --- Conditional VAE (CVAE) ---
class ConditionalVAE(nn.Module):
    def __init__(self, input_dim, n_conditions, hidden_dims=[512, 256], latent_dim=32):
        super(ConditionalVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_conditions = n_conditions

        # Encoder
        # Input: [Data, Condition]
        encoder_layers = []
        prev_dim = input_dim + n_conditions 
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        # Input: [Latent, Condition]
        decoder_layers = []
        reversed_hidden = hidden_dims[::-1]
        prev_dim = latent_dim + n_conditions
        for h_dim in reversed_hidden:
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x, c):
        # Concatenate x and condition
        inputs = torch.cat([x, c], dim=1)
        h = self.encoder(inputs)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        # Concatenate z and condition
        inputs = torch.cat([z, c], dim=1)
        return self.decoder(inputs)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, c)
        return recon_x, mu, logvar
