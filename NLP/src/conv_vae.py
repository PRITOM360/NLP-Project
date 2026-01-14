import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvVAE(nn.Module):
    def __init__(self, in_channels=1, latent_dim=64, hidden_dims=[32, 64, 128, 256]):
        super(ConvVAE, self).__init__()
        self.latent_dim = latent_dim

        # Encoder
        modules = []
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU())
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)
        
        # We need to know the flattened size after convolutions to connect to FC layers.
        # This is dynamically calculated in forward if not fixed, but for VAE usually 
        # we pick a standard input size or pass a dummy input to calculate.
        # Here we assume a flexible approach where we lazily init or store the shape during forward.
        self.fc_mu = None
        self.fc_var = None
        self.decoder_input = None
        
        # Decoder layers (mirrored)
        reversed_hidden = hidden_dims[::-1]
        
        self.decoder_layers = nn.ModuleList()
        for i in range(len(reversed_hidden) - 1):
            self.decoder_layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(reversed_hidden[i], reversed_hidden[i + 1], 
                                       kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm2d(reversed_hidden[i + 1]),
                    nn.LeakyReLU())
            )
        
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(reversed_hidden[-1], reversed_hidden[-1], 
                               kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(reversed_hidden[-1]),
            nn.LeakyReLU(),
            nn.Conv2d(reversed_hidden[-1], out_channels=1, # output is 1 channel (spectrogram)
                      kernel_size=3, padding=1),
            nn.Sigmoid() # Output [0, 1] for spectrograms
        )

    def _init_linear(self, shape):
        self.flatten_dim = shape[1] * shape[2] * shape[3]
        self.last_c, self.last_h, self.last_w = shape[1], shape[2], shape[3]
        
        self.fc_mu = nn.Linear(self.flatten_dim, self.latent_dim).to(shape[0].device)
        self.fc_var = nn.Linear(self.flatten_dim, self.latent_dim).to(shape[0].device)
        self.decoder_input = nn.Linear(self.latent_dim, self.flatten_dim).to(shape[0].device)

    def encode(self, x):
        result = self.encoder(x)
        if self.fc_mu is None:
            self._init_linear(result.shape) # Lazy initialization of FC layers based on input size
            
        result = torch.flatten(result, start_dim=1)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        return mu, log_var

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        result = self.decoder_input(z)
        result = result.view(-1, self.last_c, self.last_h, self.last_w)
        
        for layer in self.decoder_layers:
            result = layer(result)
            
        result = self.final_layer(result)
        return result

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decode(z)
        
        # Handle slight shape mismatches due to padding/strides
        if recon_x.shape != x.shape:
            recon_x = F.interpolate(recon_x, size=x.shape[2:])
            
        return recon_x, mu, log_var

def vae_loss_function(recon_x, x, mu, logvar, kl_weight=1.0):
    # BCE is often used for normalized [0,1] images/spectrograms
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + kl_weight * kld_loss) / x.size(0), recon_loss / x.size(0), kld_loss / x.size(0)