import os
import glob
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import argparse
from tqdm import tqdm

class LyricsEmbedder:
    def __init__(self, model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Initializes the embedder with a multilingual model.
        """
        print(f"Loading model: {model_name}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        print(f"Model loaded on {device}.")

    def embed_texts(self, texts):
        """
        Converts a list of strings into a numpy array of embeddings.
        """
        # encode returns numpy array by default
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embeddings

def process_lyrics_folder(input_dir, output_path, metadata_path):
    """
    Reads .txt files from input_dir, embeds them, and saves to .npy.
    """
    # 1. Find text files
    search_pattern = os.path.join(input_dir, "*.txt")
    files = sorted(glob.glob(search_pattern))
    
    if not files:
        print(f"No .txt files found in {input_dir}")
        # Create a dummy file just to show it works if directory is empty
        dummy_path = os.path.join(input_dir, "sample_bangla.txt")
        with open(dummy_path, "w", encoding="utf-8") as f:
            f.write("আমি বাংলায় গান গাই (I sing in Bangla)")
        print(f"Created dummy file: {dummy_path}")
        files = [dummy_path]

    print(f"Found {len(files)} lyric files.")

    # 2. Read contents
    filenames = []
    lyrics_texts = []
    
    print("Reading files...")
    for filepath in files:
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read().strip()
                if content: # Skip empty files
                    filenames.append(os.path.basename(filepath))
                    lyrics_texts.append(content)
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    if not lyrics_texts:
        print("No valid lyrics content found.")
        return

    # 3. Embed
    embedder = LyricsEmbedder()
    embeddings = embedder.embed_texts(lyrics_texts)
    
    # 4. Save Embeddings
    print(f"Saving embeddings shape {embeddings.shape} to {output_path}...")
    np.save(output_path, embeddings)
    
    # 5. Save Metadata (filenames)
    print(f"Saving metadata to {metadata_path}...")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        for name in filenames:
            f.write(f"{name}\n")

    print("Done.")

if __name__ == "__main__":
    # Default Paths
    DEFAULT_IN = "data/raw/lyrics"
    DEFAULT_OUT_DIR = "data/processed"
    
    os.makedirs(DEFAULT_IN, exist_ok=True)
    os.makedirs(DEFAULT_OUT_DIR, exist_ok=True)

    OUTPUT_EMBEDDINGS = os.path.join(DEFAULT_OUT_DIR, "lyrics_embeddings.npy")
    OUTPUT_META = os.path.join(DEFAULT_OUT_DIR, "lyrics_filenames.txt")

    process_lyrics_folder(DEFAULT_IN, OUTPUT_EMBEDDINGS, OUTPUT_META)
