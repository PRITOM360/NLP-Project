import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicVAE(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512, 256], latent_dim=32):
        super(BasicVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        decoder_layers = []
        reversed_hidden = hidden_dims[::-1]
        prev_dim = latent_dim
        for h_dim in reversed_hidden:
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        
        # Output layer
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        # Note: No activation here if using MSELoss on raw features. 
        # If input is [0,1] (like MelSpec), Sigmoid is usually added.
        # We will assume inputs are standardized (MFCCs) or just use MSE on logits.
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

def vae_loss_function(recon_x, x, mu, logvar, kl_weight=1.0):
    """
    Computes VAE loss: Reconstruction + KL Divergence
    """
    # Reconstruction loss (MSE)
    # Sum over features, mean over batch usually, but let's stick to 'sum' for ELBO 
    # and normalize by batch size outside if needed. 
    # Standard practice: reduction='sum' divided by batch size later or keep it sum.
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')

    # KL Divergence
    # -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return (recon_loss + kl_weight * kld_loss) / x.size(0), recon_loss / x.size(0), kld_loss / x.size(0)