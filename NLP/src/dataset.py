import torch
from torch.utils.data import Dataset

class HybridDataset(Dataset):
    def __init__(self, audio_data, lyrics_data):
        self.audio_data = audio_data
        self.lyrics_data = lyrics_data

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return {
            'audio': self.audio_data[idx],
            'lyrics': self.lyrics_data[idx]
        }
