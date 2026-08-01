import numpy as np
import pyaudio
import librosa
import tensorflow as tf
import time

TFLITE_MODEL = "hey_iris.tflite"
SR = 16000
CHUNK_SAMPLES = 4000 
BUFFER_SAMPLES = 16000 
N_MFCC, N_FFT, HOP_LENGTH, EXPECTED_FRAMES = 40, 1024, 512, 32


print("Loading TFLite Engine...")
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def extract_mfcc(audio_data):
    mfcc = librosa.feature.mfcc(y=audio_data, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    if mfcc.shape[1] > EXPECTED_FRAMES:
        mfcc = mfcc[:, :EXPECTED_FRAMES]
    elif mfcc.shape[1] < EXPECTED_FRAMES:
        pad_width = EXPECTED_FRAMES - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0), (0, pad_width)), mode='constant')
    return mfcc[np.newaxis, ..., np.newaxis].astype(np.float32)

p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paInt16, channels=1, rate=SR, input=True, frames_per_buffer=CHUNK_SAMPLES)
audio_buffer = np.zeros(BUFFER_SAMPLES, dtype=np.float32)

consecutive_triggers = 0
TRIGGER_THRESHOLD = 0.975
REQUIRED_CONSECUTIVE = 2 

print("🎙️ TFLite Engine Running. Listening for 'Hey Iris' (Using <1% CPU)...")

try:
    while True:
        raw_data = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
        chunk = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0 
        
        audio_buffer[:-CHUNK_SAMPLES] = audio_buffer[CHUNK_SAMPLES:]
        audio_buffer[-CHUNK_SAMPLES:] = chunk
        
        features = extract_mfcc(audio_buffer)
        
        interpreter.set_tensor(input_details[0]['index'], features)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0][0]
        print(f"Prediction: {prediction:.4f}", end='\r')
        if prediction > TRIGGER_THRESHOLD:
            consecutive_triggers += 1
        else:
            consecutive_triggers = 0
            
        if consecutive_triggers >= REQUIRED_CONSECUTIVE:
            print("\n🟢 WAKE WORD DETECTED! 🟢")            
            consecutive_triggers = 0
            audio_buffer = np.zeros(BUFFER_SAMPLES, dtype=np.float32)
            time.sleep(1.5)
            print("Listening...")

except KeyboardInterrupt:
    print("\nStopping...")
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()