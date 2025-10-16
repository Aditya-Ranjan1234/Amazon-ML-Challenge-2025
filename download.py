import pandas as pd
import os
import requests
from pathlib import Path
import time
from tqdm import tqdm

def download_image_sequential(image_link, savefolder, max_retries=3):
    """Download a single image with retry logic"""
    if not isinstance(image_link, str):
        return

    filename = Path(image_link).name
    image_save_path = os.path.join(savefolder, filename)

    if os.path.exists(image_save_path):
        return

    for attempt in range(max_retries):
        try:
            response = requests.get(image_link, timeout=10, stream=True)
            response.raise_for_status()

            with open(image_save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            return  # Success

        except Exception as e:
            print(f'Attempt {attempt + 1} failed for {filename}: {str(e)}')
            if attempt < max_retries - 1:
                time.sleep(1)  # Wait before retry

    print(f'Failed to download: {filename}')

def download_images_sequential(image_links, download_folder, batch_size=100):
    """Download images in batches to avoid memory issues"""
    if not os.path.exists(download_folder):
        os.makedirs(download_folder)

    print(f'Downloading {len(image_links)} images in batches of {batch_size}...')

    for i in tqdm(range(0, len(image_links), batch_size)):
        batch = image_links[i:i + batch_size]

        for link in batch:
            download_image_sequential(link, download_folder)

        # Small delay between batches to be respectful
        if i + batch_size < len(image_links):
            time.sleep(0.5)

# Load data
print('Loading datasets...')
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')

print(f'Training samples: {len(train_df)}')
print(f'Test samples: {len(test_df)}')

# Get image links
train_links = train_df['image_link'].dropna().tolist()
test_links = test_df['image_link'].dropna().tolist()

print(f'Images to download - Train: {len(train_links)}, Test: {len(test_links)}')

# Download training images (sequential to avoid Windows multiprocessing issues)
print('Downloading training images...')
download_images_sequential(train_links, 'images/train/')

# Download test images
print('Downloading test images...')
download_images_sequential(test_links, 'images/test/')

print('All images downloaded successfully!')
