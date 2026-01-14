# VAE-based Hybrid Audio+Lyrics Clustering

This project implements an unsupervised learning pipeline for clustering hybrid language music tracks (English + Bangla), fulfilling the requirements for the **Neural Networks Course Project (Jan 2026)**.

It explores various VAE architectures to extract latent representations from audio spectrograms and multilingual lyrics, benchmarking them against standard baselines.

## Project Tasks Implemented
*   **Easy:** Basic VAE, K-Means Clustering, PCA Baseline comparison.
*   **Medium:** ConvVAE (Spectrograms), Multimodal Fusion (Audio+Lyrics), Advanced Metrics (Silhouette, DB, ARI).
*   **Hard:** Beta-VAE, CVAE (Conditional VAE), Latent Disentanglement visualization.

## Quickstart

### 1. Installation
```bash
git clone <repo_url>
cd project
pip install -r requirements.txt
```

### 2. Data Preparation
Generates dummy hybrid data (or downloads real datasets if configured) for **English** and **Bangla** tracks.
```bash
python download_datasets.py
```

### 3. Preprocessing
Extracts MFCCs/Spectrograms and generates Multilingual BERT embeddings.
```bash
# Audio Features
python src/audio_preprocess.py --input_dir data/raw/audio --output_dir data/processed

# Lyrics Embeddings (Bangla + English support via Multilingual MiniLM)
python src/lyrics_embed.py
```

### 4. Running Baselines (PCA & Autoencoder)
Generate baseline representations for comparison as per project requirements.
```bash
python src/baselines.py --data_path data/processed/audio_mfcc.npy
```

### 5. Training VAEs
Train the core models.

**Option A: Basic VAE**
```bash
python src/train.py --config configs/vae_basic.yaml
```

**Option B: ConvVAE (Recommended)**
```bash
python src/train_conv.py --config configs/vae_conv.yaml
```

**Option C: Beta-VAE (Disentanglement)**
```bash
python src/train_beta.py --data_path data/processed/audio_mfcc.npy --beta 4.0
```

### 6. Multimodal Fusion
Fuse audio latents with lyric embeddings using a contrastive MLP.
```bash
# First, extract latents from the trained ConvVAE
python src/reconstruct_audio.py --model_path results/checkpoints/conv_vae_epoch_100.pt --output_dir results/latent_visualization

# Then, fuse with lyrics
python src/multimodal_fusion.py --mode mlp --epochs 20 --output_path results/fused_latent.npy
```

### 7. Evaluation & Comparison
Compare all methods (Baselines vs. VAEs) using Clustering Metrics (Silhouette, ARI, NMI, Purity).
```bash
python src/evaluation.py --methods "PCA:results/baselines/pca_latent.npy,Autoencoder:results/baselines/ae_latent.npy,ConvVAE:results/latent_visualization/latent_vectors.npy,Fused:results/fused_latent.npy"
```

## Directory Structure
```
project/
  ├── configs/             # YAML configs
  ├── data/                # Raw/Processed data
  ├── paper/               # NeurIPS Report Template
  ├── results/             # Saved models, plots, and logs
  └── src/                 
      ├── vae.py           # Basic VAE
      ├── conv_vae.py      # Convolutional VAE
      ├── beta_cvae.py     # Beta-VAE & CVAE
      ├── baselines.py     # PCA & Autoencoder
      ├── multimodal_fusion.py # Audio-Lyric Fusion
      ├── evaluation.py    # Clustering Metrics
      └── ...
```

## Authorship
**Prepared By:** MD ABRAR MAHIB PRITOM
**Course:** Neural Networks
**Submission Due:** January 14th, 2026# NLP-Project
