import os
import glob
import numpy as np
import librosa
import soundfile as sf
import random

HARD_NEG_DIR = "./data/raw_hard_negatives"
SR = 16000
DURATION_SAMPLES = 16000

N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512
EXPECTED_FRAMES = 32

def pad_or_trim(audio):
    """Ensures audio is exactly 1 second long"""
    length = len(audio)
    if length > DURATION_SAMPLES:
        start = random.randint(0, length - DURATION_SAMPLES)
        return audio[start : start + DURATION_SAMPLES]
    elif length < DURATION_SAMPLES:
        pad_total = DURATION_SAMPLES - length
        pad_left = random.randint(0, pad_total)
        pad_right = pad_total - pad_left
        return np.pad(audio, (pad_left, pad_right), mode='constant')
    return audio

print("Loading existing dataset arrays... This might take a few seconds.")
X = np.load('X_data.npy')
y = np.load('y_data.npy')

print(f"Current Dataset Size: {len(X)} files.")

new_files = glob.glob(f"{HARD_NEG_DIR}/*.wav")
if len(new_files) == 0:
    print("No files found in hard_negatives folder!")
    exit()

print(f"Processing {len(new_files)} Hard Negatives...")

new_X = []
new_y = []

for file_path in new_files:
    try:
        audio, _ = librosa.load(file_path, sr=SR)
        audio = pad_or_trim(audio)
        
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
        
        if mfcc.shape[1] > EXPECTED_FRAMES:
            mfcc = mfcc[:, :EXPECTED_FRAMES]
        elif mfcc.shape[1] < EXPECTED_FRAMES:
            pad_width = EXPECTED_FRAMES - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0,0), (0, pad_width)), mode='constant')
            
        mfcc_cnn = mfcc[..., np.newaxis]
        
        new_X.append(mfcc_cnn)
        new_y.append(0.0)
        
    except Exception as e:
        print(f"Could not process {file_path}: {e}")

new_X = np.array(new_X, dtype=np.float32)
new_y = np.array(new_y, dtype=np.float32)
X_updated = np.concatenate((X, new_X), axis=0)
y_updated = np.concatenate((y, new_y), axis=0)

print(f"Successfully injected! New Dataset Size: {len(X_updated)} files.")

print("Saving updated dataset arrays...")
np.save('X_data.npy', X_updated)
np.save('y_data.npy', y_updated)

print("DONE! You are ready to run training.py again.")