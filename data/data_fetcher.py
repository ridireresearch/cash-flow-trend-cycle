import os
import requests
import pandas as pd
from pathlib import Path

def download_file(url, filepath):
    if os.path.exists(filepath):
        print(f"File {filepath} already exists. Skipping download.")
        return
        
    print(f"Downloading {url} to {filepath}...")
    try:
        response = requests.get(url, allow_redirects=True, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        with open(filepath, 'wb') as f:
            f.write(response.content)
        print("Download complete.")
    except Exception as e:
        print(f"Failed to download from {url}. Error: {e}")
        print(f"Please manually download the file and save it to {filepath}")
        raise

def fetch_data():
    raw_dir = Path('data/raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    shiller_path = raw_dir / 'ie_data.xls'
    goyal_path = raw_dir / 'PredictorData2022.xlsx'
    
    # Shiller Data URL
    shiller_url = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
    download_file(shiller_url, shiller_path)
    
    # Goyal Data URL (Best effort, URL might change)
    # The user might have to download this manually if the Google sites link redirects/fails
    goyal_url = "https://docs.google.com/uc?export=download&id=1bM7GQCB-x6h7HqD6A-rGjXj_E55y5v0V"
    # Actually, Amit Goyal's dataset is often linked from his site. We'll try the direct link or prompt manual download.
    if not goyal_path.exists():
        print("Please ensure PredictorData2022.xlsx is downloaded and placed in data/raw/ directory.")
        print("You can find it at Amit Goyal's website: https://sites.google.com/view/agoyal145")
        # We won't strictly raise if it's absent right now, but preprocessing will fail if it's missing.

if __name__ == "__main__":
    fetch_data()
