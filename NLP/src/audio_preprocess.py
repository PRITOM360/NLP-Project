import os
import glob
import numpy as np
import librosa
import argparse
import unittest
import soundfile as sf
from tqdm import tqdm

class AudioPreprocessor:
    def __init__(self, sr=16000, n_mels=128, n_fft=2048, hop_length=512, n_mfcc=40, fixed_duration=10.0):
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mfcc = n_mfcc
        self.target_length = int(np.ceil(fixed_duration * sr / hop_length))

    def process_file(self, filepath):
        try:
            # Load audio
            y, _ = librosa.load(filepath, sr=self.sr)
            
            # Pad or truncate to fixed duration
            target_samples = self.target_length * self.hop_length
            if len(y) < target_samples:
                y = np.pad(y, (0, target_samples - len(y)))
            else:
                y = y[:target_samples]

            # 1. Log-Mel Spectrogram
            S = librosa.feature.melspectrogram(y=y, sr=self.sr, n_fft=self.n_fft, 
                                               hop_length=self.hop_length, n_mels=self.n_mels)
            log_S = librosa.power_to_db(S, ref=np.max)
            
            # Normalize Log-Mel to [0, 1] (assuming min is approx -80dB)
            # A common heuristic for audio is shifting by 80dB
            log_S = (log_S + 80) / 80
            log_S = np.clip(log_S, 0, 1)

            # Ensure exact length (spectrogram frames can vary slightly)
            if log_S.shape[1] < self.target_length:
                log_S = np.pad(log_S, ((0, 0), (0, self.target_length - log_S.shape[1])))
            else:
                log_S = log_S[:, :self.target_length]

            # 2. MFCC
            mfccs = librosa.feature.mfcc(S=librosa.db_to_power(log_S * 80), sr=self.sr, n_mfcc=self.n_mfcc)
            
            # Standardize MFCCs (mean=0, std=1) across time for this track
            mfcc_mean = np.mean(mfccs, axis=1, keepdims=True)
            mfcc_std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
            mfccs = (mfccs - mfcc_mean) / mfcc_std

            # Ensure exact length
            if mfccs.shape[1] < self.target_length:
                mfccs = np.pad(mfccs, ((0, 0), (0, self.target_length - mfccs.shape[1])))
            else:
                mfccs = mfccs[:, :self.target_length]

            return log_S, mfccs
            
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            return None, None

def process_dataset(input_dir, output_dir, **kwargs):
    os.makedirs(output_dir, exist_ok=True)
    
    preprocessor = AudioPreprocessor(**kwargs)
    
    files = sorted(glob.glob(os.path.join(input_dir, "*.wav"))) +
            sorted(glob.glob(os.path.join(input_dir, "*.mp3")))
            
    if not files:
        print(f"No audio files found in {input_dir}")
        return

    mel_list = []
    mfcc_list = []
    valid_files = []

    print(f"Processing {len(files)} files...")
    for f in tqdm(files):
        mel, mfcc = preprocessor.process_file(f)
        if mel is not None:
            mel_list.append(mel)
            mfcc_list.append(mfcc)
            valid_files.append(os.path.basename(f))

    if mel_list:
        # Stack into (N, n_mels, T) and (N, n_mfcc, T)
        mel_array = np.stack(mel_list)
        mfcc_array = np.stack(mfcc_list)
        
        mel_path = os.path.join(output_dir, "audio_mel.npy")
        mfcc_path = os.path.join(output_dir, "audio_mfcc.npy")
        meta_path = os.path.join(output_dir, "audio_filenames.txt")
        
        np.save(mel_path, mel_array)
        np.save(mfcc_path, mfcc_array)
        
        with open(meta_path, 'w') as f:
            for name in valid_files:
                f.write(f"{name}\n")
                
        print(f"Saved Mel shape: {mel_array.shape} to {mel_path}")
        print(f"Saved MFCC shape: {mfcc_array.shape} to {mfcc_path}")
    else:
        print("No valid audio processed.")

def test_preprocess():
    print("\nRunning Test Preprocess...")
    # Create dummy wav
    dummy_path = "test_tone.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr) # 1 second
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(dummy_path, x, sr)
    
    processor = AudioPreprocessor(fixed_duration=1.0) # 1 sec fixed
    mel, mfcc = processor.process_file(dummy_path)
    
    try:
        assert mel is not None
        assert mel.shape == (128, 32)  
        assert mfcc.shape == (40, 32)
        print("Test Passed: Shapes are correct.")
        print(f"Mel Shape: {mel.shape}, MFCC Shape: {mfcc.shape}")
    except AssertionError as e:
        print(f"Test Failed: {e}")
    finally:
        if os.path.exists(dummy_path):
            os.remove(dummy_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Audio for VAE")
    parser.add_argument("--input_dir", type=str, default="data/raw/audio")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--test", action="store_true", help="Run unit test")
    
    args = parser.parse_args()
    
    if args.test:
        test_preprocess()
    else:
        process_dataset(args.input_dir, args.output_dir)
