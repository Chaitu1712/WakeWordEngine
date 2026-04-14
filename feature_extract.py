import os
import glob
import random
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm
from multiprocessing import Pool

POS_DIR = "./data/processed_positives"
NEG_DIR = "./data/processed_negatives"

SR = 16000
N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512
EXPECTED_FRAMES = 32

def extract_mfcc(data_tuple):
    """Converts 1 audio file into a 2D MFCC array"""
    file_path, label = data_tuple
    try:
        audio, _ = sf.read(file_path)
        
        mfcc = librosa.feature.mfcc(
            y=audio, 
            sr=SR, 
            n_mfcc=N_MFCC, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH
        )
        
        if mfcc.shape[1] > EXPECTED_FRAMES:
            mfcc = mfcc[:, :EXPECTED_FRAMES]
        elif mfcc.shape[1] < EXPECTED_FRAMES:
            pad_width = EXPECTED_FRAMES - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0,0), (0, pad_width)), mode='constant')
            
        return (mfcc, label)
    except Exception as e:
        return None

if __name__ == '__main__':
    pos_files = glob.glob(f"{POS_DIR}/*.wav")
    neg_files = glob.glob(f"{NEG_DIR}/*.wav")
    
    print(f"Total Positives available: {len(pos_files)}")
    print(f"Total Negatives available: {len(neg_files)}")
    
    target_neg_count = min(len(pos_files) * 3, len(neg_files))
    random.shuffle(neg_files)
    neg_files = neg_files[:target_neg_count]
    
    print(f"Using {len(pos_files)} Positives and {len(neg_files)} Negatives to prevent AI bias.")
    
    dataset_files = [(f, 1) for f in pos_files] + [(f, 0) for f in neg_files]
    random.shuffle(dataset_files)
    
    print("Extracting MFCC features... (This uses all CPU cores)")
    X = []
    y = []
    
    with Pool() as p:
        results = list(tqdm(p.imap_unordered(extract_mfcc, dataset_files, chunksize=100), 
                            total=len(dataset_files)))
        
    print("Compiling dataset arrays...")
    for res in results:
        if res is not None:
            X.append(res[0])
            y.append(res[1])
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    
    X = X[..., np.newaxis]
    
    print(f"Final Data Shape: X={X.shape}, y={y.shape}")
    
    print("Saving to disk (this might take a minute)...")
    np.save('X_data.npy', X)
    np.save('y_data.npy', y)