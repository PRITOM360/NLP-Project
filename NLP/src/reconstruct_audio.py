import os
import argparse
import numpy as np
import torch
import soundfile as sf
import librosa
from src.conv_vae import ConvVAE

def invert_spectrogram(log_mel, sr=16000, n_fft=2048, hop_length=512):
    """
    Converts normalized Log-Mel Spectrogram back to Audio using Griffin-Lim.
    
    Args:
        log_mel: (n_mels, time) numpy array in range [0, 1]
    """
    # 1. Denormalize: [0, 1] -> [-80 dB, 0 dB] (Approx reverse of preprocessing)
    # The preprocess was: (log_S + 80) / 80
    # So reverse is: log_S * 80 - 80
    log_mel_db = log_mel * 80.0 - 80.0
    
    # 2. DB to Power: Log-Mel -> Mel Power
    mel_power = librosa.db_to_power(log_mel_db)
    
    # 3. Mel to Audio (Griffin-Lim)
    # librosa.feature.inverse.mel_to_audio automatically handles Mel->Stft->GriffinLim
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power, 
        sr=sr, 
        n_fft=n_fft, 
        hop_length=hop_length, 
        n_iter=32
    )
    return audio

def reconstruct_samples(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    print(f"Loading data from {args.data_path}...")
    data = np.load(args.data_path)
    # Take first N samples
    samples = data[:args.num_samples]
    
    # Prepare Tensor (N, 1, H, W)
    if len(samples.shape) == 3:
        samples_tensor = torch.FloatTensor(samples).unsqueeze(1).to(device)
    else:
        samples_tensor = torch.FloatTensor(samples).to(device)
        
    # 2. Load Model
    print(f"Loading model from {args.model_path}...")
    # Initialize with default params or pass them if they differ significantly
    model = ConvVAE(latent_dim=args.latent_dim).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    # 3. Reconstruct
    print("Running inference...")
    with torch.no_grad():
        recon_batch, _, _ = model(samples_tensor)
        
    recon_batch = recon_batch.cpu().numpy().squeeze(1) # (N, H, W)
    
    # 4. Save Audio
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Reconstructing {args.num_samples} samples...")
    for i in range(args.num_samples):
        # Original
        original_audio = invert_spectrogram(samples[i])
        orig_path = os.path.join(output_dir, f"original_{i:03d}.wav")
        sf.write(orig_path, original_audio, 16000)
        
        # Reconstructed
        recon_audio = invert_spectrogram(recon_batch[i])
        recon_path = os.path.join(output_dir, f"recon_{i:03d}.wav")
        sf.write(recon_path, recon_audio, 16000)
        
        print(f"Saved pair {i}: {orig_path}, {recon_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/processed/audio_mel.npy")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained ConvVAE checkpoint")
    parser.add_argument("--output_dir", type=str, default="results/reconstructions")
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=3)
    
    args = parser.parse_args()
    reconstruct_samples(args)
