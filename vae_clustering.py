"""
VAE (Variational Autoencoder) Clustering Module
Implements VAE for dimension reduction and clustering
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class VAE(nn.Module):
    """
    Variational Autoencoder for dimension reduction.
    """
    def __init__(self, input_dim, latent_dim=32):
        super(VAE, self).__init__()
        
        # Encoder
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # Decoder
        self.fc3 = nn.Linear(latent_dim, 256)
        self.fc4 = nn.Linear(256, 512)
        self.fc5 = nn.Linear(512, input_dim)
        
    def encode(self, x):
        """Encode input to latent space."""
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode from latent space."""
        h = F.relu(self.fc3(z))
        h = F.relu(self.fc4(h))
        return torch.sigmoid(self.fc5(h))
    
    def forward(self, x):
        """Forward pass through VAE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta=0.1):
    """
    VAE loss function: Reconstruction loss + KL divergence.
    
    Parameters:
    - recon_x: Reconstructed input
    - x: Original input
    - mu: Mean of latent distribution
    - logvar: Log variance of latent distribution
    - beta: Weight for KL divergence term
    """
    # Reconstruction loss (Binary Cross Entropy)
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + beta * KLD


def train_vae(feature_matrix, latent_dim=32, num_epochs=50, batch_size=128,
              learning_rate=1e-3, beta=0.1, device=None):
    """
    Train VAE model for dimension reduction.
    
    Parameters:
    - feature_matrix: Input feature matrix (numpy array)
    - latent_dim: Dimension of latent space
    - num_epochs: Number of training epochs
    - batch_size: Batch size for training
    - learning_rate: Learning rate
    - beta: Weight for KL divergence
    - device: torch device (cuda/cpu)
    
    Returns:
    - vae: Trained VAE model
    - latent_features: Encoded latent features
    """
    # Device setup
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Training VAE on device: {device}")
    
    # Normalize features
    feature_matrix_normalized = feature_matrix.astype(np.float32) / 255.0
    
    # Convert to torch tensor
    feature_matrix_tensor = torch.tensor(feature_matrix_normalized, dtype=torch.float32).to(device)
    
    # Create dataset and dataloader
    dataset = TensorDataset(feature_matrix_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize VAE
    input_dim = feature_matrix.shape[1]
    vae = VAE(input_dim, latent_dim).to(device)
    
    # Optimizer
    optimizer = torch.optim.Adam(vae.parameters(), lr=learning_rate)
    
    # Training loop
    vae.train()
    for epoch in tqdm(range(num_epochs), desc="VAE Training"):
        train_loss = 0
        for batch_idx, (data,) in enumerate(dataloader):
            data = data.to(device)
            optimizer.zero_grad()
            
            recon_batch, mu, logvar = vae(data)
            loss = vae_loss(recon_batch, data, mu, logvar, beta)
            
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        
        avg_loss = train_loss / len(dataloader.dataset)
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')
    
    # Extract latent features
    vae.eval()
    with torch.no_grad():
        mu, _ = vae.encode(feature_matrix_tensor)
        latent_features = mu.cpu().numpy()
    
    print(f"VAE training completed!")
    print(f"Latent features shape: {latent_features.shape}")
    
    return vae, latent_features


def encode_features(vae, feature_matrix, device=None):
    """
    Encode features using trained VAE.
    
    Parameters:
    - vae: Trained VAE model
    - feature_matrix: Input feature matrix
    - device: torch device
    
    Returns:
    - latent_features: Encoded latent features
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vae.eval()
    
    # Normalize and convert to tensor
    feature_matrix_normalized = feature_matrix.astype(np.float32) / 255.0
    feature_tensor = torch.tensor(feature_matrix_normalized, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        mu, _ = vae.encode(feature_tensor)
        latent_features = mu.cpu().numpy()
    
    return latent_features


def reconstruct_from_latent(vae, latent_features, device=None):
    """
    Reconstruct features from latent space.
    
    Parameters:
    - vae: Trained VAE model
    - latent_features: Latent features
    - device: torch device
    
    Returns:
    - reconstructed: Reconstructed features
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vae.eval()
    
    latent_tensor = torch.tensor(latent_features, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        reconstructed = vae.decode(latent_tensor)
        reconstructed = reconstructed.cpu().numpy()
    
    return reconstructed


if __name__ == "__main__":
    # Test code
    print("VAE Clustering Module Test")
    
    # Create dummy data
    num_samples = 100
    feature_dim = 128 * 128
    dummy_features = np.random.randint(0, 256, (num_samples, feature_dim), dtype=np.uint8)
    
    print(f"Dummy features shape: {dummy_features.shape}")
    
    # Train VAE
    vae, latent_features = train_vae(
        dummy_features,
        latent_dim=32,
        num_epochs=10,
        batch_size=32
    )
    
    print(f"Latent features shape: {latent_features.shape}")
    print("VAE test completed successfully!")



