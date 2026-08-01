# 🎙️ "Hey Iris" - Custom Wake Word Engine

An end-to-end, locally trained Machine Learning pipeline for building a lightweight Keyword Spotting (KWS) / Wake Word engine from scratch. 

This project uses **Piper TTS** for offline synthetic data generation, standardizes and augments audio with custom DSP math, trains a **Convolutional Neural Network (CNN)** using TensorFlow, and deploys it using a real-time sliding-window inference script via PyAudio.

---

## 🚀 Features
* **100% Offline Data Generation:** Uses Piper TTS to generate thousands of diverse positive samples without API limits.
* **Custom Data Augmentation:** Built-in numpy math to mix environmental noise and handle time-shifting without relying on heavy C-compiled libraries (Bypasses AVX instruction errors).
* **High-Speed Processing:** Utilizes Python `multiprocessing` and `soundfile` to chew through 100,000+ negative audio files in minutes.
* **GPU-Accelerated Training:** Optimized for NVIDIA GPUs (e.g., RTX 5050) to train the neural network in under 5 minutes.
* **Real-Time Sliding Window:** Live microphone inference with "debouncing" logic and model warm-up to prevent cold-start latency.
* **Hard Negative Mining pipeline:** Easily inject tricky phrases (like "Get Coffee") directly into the dataset to eliminate false positives without rebuilding the whole dataset.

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
│   └── raw_hard_negatives/    # Tricky phrases (e.g., "Get Coffee")
├── piper_voices/              # Downloaded Piper .onnx TTS models
├── generate_tts.py            # Day 1: Piper TTS generation
├── data_augmentation.py       # Day 2: Audio standardizing & noise mixing
├── feature_extract.py         # Day 3: MFCC 2D matrix extraction
├── training.py                # Day 4: TensorFlow CNN training
├── run_engine.py              # The Live Microphone Inference script
├── hey_iris_model.keras       # The trained Neural Network
├── requirements.txt           # Python Requirements
└── README.md                  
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

---

## 🎙️ Running the Live Engine

Once the model is trained, start the real-time listening script. It captures audio in 0.25s chunks, feeding a 1-second sliding window into the CNN.

```bash
python run_engine.py
```
*Note: The script includes a "Warm-up" prediction on startup to allocate GPU VRAM, ensuring instant response times when the microphone starts listening.*

---

## 🔨 Hard Negative Mining (Fixing False Positives)

Neural Networks often trigger on phrases with similar acoustic prosody/rhythm (e.g., confusing "Hey Iris" with "Get Coffee" or "Get Uhhh"). 

To eliminate these without reprocessing the 100,000+ file dataset:
1. Record or generate synthetic versions of the confusing phrases.
2. Place them into `data/hard_negatives/`.
3. Run `python day4_train.py` to retrain the brain.
4. *(Optional):* Increase the `TRIGGER_THRESHOLD` inside `run_engine.py` from `0.85` to `0.98`.

---
*Built with Python, TensorFlow, and Librosa.*
