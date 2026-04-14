import numpy as np
import pyaudio
import librosa
import tensorflow as tf
import time
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

MODEL_PATH = "hey_iris_model.keras"
SR = 16000
CHUNK_SAMPLES = 4000
BUFFER_SAMPLES = 16000

N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512
EXPECTED_FRAMES = 32

print("Loading Wake Word Brain...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Warming up the neural network...")
dummy_features = np.zeros((1, N_MFCC, EXPECTED_FRAMES, 1), dtype=np.float32)
model.predict(dummy_features, verbose=0) 

print("Brain loaded and warmed up successfully!\n")

def extract_mfcc(audio_data):
    """Converts the live audio buffer into the 2D image for the AI."""
    mfcc = librosa.feature.mfcc(y=audio_data, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    
    if mfcc.shape[1] > EXPECTED_FRAMES:
        mfcc = mfcc[:, :EXPECTED_FRAMES]
    elif mfcc.shape[1] < EXPECTED_FRAMES:
        pad_width = EXPECTED_FRAMES - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0), (0, pad_width)), mode='constant')
        
    return mfcc[np.newaxis, ..., np.newaxis]

p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paInt16,
                channels=1,
                rate=SR,
                input=True,
                frames_per_buffer=CHUNK_SAMPLES)

audio_buffer = np.zeros(BUFFER_SAMPLES, dtype=np.float32)

consecutive_triggers = 0
TRIGGER_THRESHOLD = 0.95
REQUIRED_CONSECUTIVE = 2

print("=================================================")
print("🎙️  ENGINE RUNNING. LISTENING FOR 'HEY IRIS'...")
print("=================================================")

try:
    while True:
        raw_data = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
        chunk = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
        
        audio_buffer[:-CHUNK_SAMPLES] = audio_buffer[CHUNK_SAMPLES:]
        audio_buffer[-CHUNK_SAMPLES:] = chunk
        
        features = extract_mfcc(audio_buffer)
        
        prediction = model.predict(features, verbose=0)[0][0]
        
        if prediction > TRIGGER_THRESHOLD:
            consecutive_triggers += 1
        else:
            consecutive_triggers = 0
            print(".", end="", flush=True)
            
        if consecutive_triggers >= REQUIRED_CONSECUTIVE:
            print("\n")
            print("🟢=======================================🟢")
            print("        WAKE WORD 'HEY IRIS' DETECTED!     ")
            print("🟢=======================================🟢")
            
            consecutive_triggers = 0
            audio_buffer = np.zeros(BUFFER_SAMPLES, dtype=np.float32)
            
            
            time.sleep(1.5)
            print("\nListening...")

except KeyboardInterrupt:
    print("\nStopping Engine...")
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()