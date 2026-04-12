import os
import glob
import random
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool

SR = 16000 
DURATION_SAMPLES = 16000
RAW_POS_DIR = "./data/raw_positives"
RAW_NEG_DIR = "./data/raw_negatives"
NOISE_DIR = "./data/noise"

OUT_POS_DIR = "./data/processed_positives"
OUT_NEG_DIR = "./data/processed_negatives"

os.makedirs(OUT_POS_DIR, exist_ok=True)
os.makedirs(OUT_NEG_DIR, exist_ok=True)

print("Pre-loading background noises...")
noise_files = glob.glob(f"{NOISE_DIR}/*.wav")
NOISES = []
for n_file in noise_files:
    try:
        n_audio, _ = librosa.load(n_file, sr=SR)
        if len(n_audio) > 0:
            NOISES.append(n_audio)
    except:
        pass
print(f"Loaded {len(NOISES)} noise files.")

def add_background_noise(audio):
    """Mixes random background noise into the audio using pure numpy math."""
    if not NOISES:
        return audio
        
    noise = random.choice(NOISES)
    
    if len(noise) < len(audio):
        noise = np.tile(noise, int(np.ceil(len(audio) / len(noise))))
        
    start_idx = random.randint(0, len(noise) - len(audio))
    noise_crop = noise[start_idx : start_idx + len(audio)]
    
    noise_vol = random.uniform(0.1, 0.6) * np.max(np.abs(audio) + 1e-5)
    
    mixed = audio + (noise_crop * noise_vol)
    
    mixed = np.clip(mixed, -1.0, 1.0)
    return mixed

def pad_or_trim(audio):
    """Randomly crops or pads the audio to exactly 1 second."""
    length = len(audio)
    if length > DURATION_SAMPLES:
        max_start = length - DURATION_SAMPLES
        start = random.randint(0, max_start)
        return audio[start : start + DURATION_SAMPLES]
    elif length < DURATION_SAMPLES:
        pad_total = DURATION_SAMPLES - length
        pad_left = random.randint(0, pad_total) 
        pad_right = pad_total - pad_left
        return np.pad(audio, (pad_left, pad_right), mode='constant')
    return audio

def process_positive(file_path):
    try:
        filename = os.path.basename(file_path).replace('.wav', '')
        audio, _ = librosa.load(file_path, sr=SR)
        
        clean_audio = pad_or_trim(audio)
        sf.write(os.path.join(OUT_POS_DIR, f"{filename}_clean.wav"), clean_audio, SR)
        
        for i in range(3):
            aug_audio = audio.copy()
            
            if random.random() < 0.5:
                steps = random.uniform(-2, 2)
                aug_audio = librosa.effects.pitch_shift(y=aug_audio, sr=SR, n_steps=steps)
                
            if random.random() < 0.5:
                rate = random.uniform(0.9, 1.1)
                aug_audio = librosa.effects.time_stretch(y=aug_audio, rate=rate)
                
            aug_audio = pad_or_trim(aug_audio)
            aug_audio = add_background_noise(aug_audio)
            
            sf.write(os.path.join(OUT_POS_DIR, f"{filename}_aug_{i}.wav"), aug_audio, SR)
    except Exception as e:
        pass
def process_negative(file_path):
    try:
        filename = os.path.basename(file_path)
        audio, _ = librosa.load(file_path, sr=SR)
        audio = pad_or_trim(audio)
        sf.write(os.path.join(OUT_NEG_DIR, filename), audio, SR)
    except:
        pass

if __name__ == '__main__':
    pos_files = glob.glob(f"{RAW_POS_DIR}/*.wav")
    neg_files = glob.glob(f"{RAW_NEG_DIR}/*.wav")
    
    print(f"Found {len(pos_files)} positives and {len(neg_files)} negatives.")
    print("Running custom augmentation pipeline...")

    with Pool() as p:
        list(tqdm(p.imap(process_positive, pos_files), total=len(pos_files), desc="Positives"))

    with Pool() as p:
        list(tqdm(p.imap(process_negative, neg_files), total=len(neg_files), desc="Negatives"))

    print("DAY 2 COMPLETE!")