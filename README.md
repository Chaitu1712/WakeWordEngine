# 🎙️ "Hey Iris" - Custom Wake Word Engine

An end-to-end, locally trained Machine Learning pipeline for building a lightweight Keyword Spotting (KWS) / Wake Word engine from scratch. 

This project uses **Piper TTS** for offline synthetic data generation, standardizes and augments audio with custom DSP math, trains a **Convolutional Neural Network (CNN)** using TensorFlow, and deploys it using a highly optimized, real-time TensorFlow Lite inference script.

---

## 🚀 Features
* **100% Offline Data Generation:** Uses Piper TTS to generate thousands of diverse positive samples without API limits.
* **Custom Data Augmentation:** Built-in numpy math to mix environmental noise and handle time-shifting without relying on heavy C-compiled libraries (Bypasses AVX instruction errors).
* **High-Speed Processing:** Utilizes Python `multiprocessing` and `soundfile` to chew through 100,000+ negative audio files in minutes.
* **GPU-Accelerated Training:** Optimized for NVIDIA GPUs to train the neural network rapidly.
* **TFLite Quantization:** Converts the model to an ultra-lightweight 8-bit `.tflite` format, bypassing GPU overhead and running on <1% CPU with zero cold-start latency.
* **Real-Time Sliding Window:** Live microphone inference with "debouncing" logic to prevent false triggers.
* **Hard Negative Mining pipeline:** Easily inject tricky phrases directly into the dataset to eliminate false positives without rebuilding the whole dataset.

---

## 📁 Directory Structure
```text
hey_iris_wakeword/
├── data/
│   ├── raw_positives/         # Clean TTS + self-recorded "Hey Iris"
│   ├── raw_negatives/         # Random words (Google Speech Commands)
│   ├── noise/                 # Background noise (typing, TV, fans)
│   ├── processed_positives/   # Augmented & 1-second padded positives
│   ├── processed_negatives/   # 1-second padded negatives
│   └── hard_negatives/        # Tricky phrases (e.g., false positives)
├── piper_voices/              # Downloaded Piper .onnx TTS models
├── generate_tts.py            # Day 1: Piper TTS generation
├── data_augmentation.py       # Day 2: Audio standardizing & noise mixing
├── feature_extract.py         # Day 3: MFCC 2D matrix extraction
├── training.py                # Day 4: TensorFlow CNN training
├── inject_negatives.py        # Day 5: Hard Negative Mining tool
├── export_tflite.py           # Day 6: TFLite Quantization script
├── run_tflite_engine.py       # The optimized Live Microphone Inference script
├── hey_iris_model.keras       # The trained Neural Network (Standard)
├── hey_iris.tflite            # The optimized Neural Network (Quantized)
├── requirements.txt           # Python library requirements file
└── README.md                  # This file
```

---

## 🛠️ Prerequisites & Installation

**1. Install Python Dependencies**
```bash
pip install -r requirements.txt
```

**2. Note on PyAudio**
If you are on Windows, `pip install pyaudio` usually works instantly. 
* *Ubuntu/Debian:* `sudo apt install portaudio19-dev` then `pip install pyaudio`
* *Mac:* `brew install portaudio` then `pip install pyaudio`

---

## 🧠 The Pipeline (How to Build from Scratch)

### Step 1: Data Generation (`generate_tts.py`)
Generates the base positive dataset. Ensure you have downloaded various voice models into the `piper_voices` directory from the Piper HuggingFace repository.
* Run: `python generate_tts.py`
* *Manual Step:* Record ~200 samples of your own voice and add them to `data/raw_positives/`. Download random conversational words to `data/raw_negatives/` and environmental audio to `data/noise/`.

### Step 2: Data Augmentation (`data_augmentation.py`)
Standardizes all audio files to exactly 1.0 seconds (16,000 Hz). Positives are augmented by time-shifting and dynamically overlaying background noise.
* Run: `python data_augmentation.py`

### Step 3: Feature Extraction (`feature_extract.py`)
Converts the raw audio waveforms into **MFCCs (Mel-Frequency Cepstral Coefficients)**. This translates the audio into 40x32 2D matrices (images of sound) for the neural network.
* Run: `python feature_extract.py`
* *Output:* Generates `X_data.npy` (features) and `y_data.npy` (labels).

### Step 4: Model Training (`training.py`)
Builds and trains a Convolutional Neural Network (CNN) on the extracted MFCCs.
* Run: `python training.py`
* *Output:* Saves `hey_iris_model.keras` and a `confusion_matrix.png` to evaluate accuracy.

### Step 5: Model Optimization (`export_tflite.py`)
Converts the standard Keras model into an 8-bit quantized TensorFlow Lite model, dramatically reducing file size and computational overhead for real-time inference.
* Run: `python export_tflite.py`
* *Output:* Generates `hey_iris.tflite`.

---

## 🎙️ Running the Live Engine

Once the `.tflite` model is generated, start the real-time listening script. It captures audio in 0.25s chunks, feeding a 1-second sliding window into the TFLite interpreter. 

```bash
python run_tflite_engine.py
```
Because it uses the TFLite framework, this script bypasses the GPU and runs efficiently on the CPU with zero cold-start latency. It will print a notification to the console whenever the wake word is detected.

---

## 🔨 Hard Negative Mining (Fixing False Positives)

Neural Networks often trigger on phrases with similar acoustic prosody/rhythm. To eliminate these without reprocessing the 100,000+ file dataset:

1. Record or generate synthetic versions of the confusing phrases.
2. Place them into `data/hard_negatives/`.
3. Run `python inject_negatives.py` to append them to your `.npy` arrays as `0`s (Negatives).
4. Run `python training.py` to retrain the model.
5. Run `python export_tflite.py` to update the optimized engine.
6. *(Optional):* Increase the `TRIGGER_THRESHOLD` inside `run_tflite_engine.py` from `0.85` to `0.97`.

---
*Built with Python, TensorFlow, and Librosa.*