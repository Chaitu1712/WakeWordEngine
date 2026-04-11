import os
import subprocess
import glob

WAKE_WORD = "Hey Iris"
VOICES_DIR = "./piper_voice"
OUTPUT_DIR = "./data/raw_positives"

os.makedirs(OUTPUT_DIR, exist_ok=True)

voice_models = glob.glob(f"{VOICES_DIR}/*.onnx")

phrases = [
    f"{WAKE_WORD}",
    f"{WAKE_WORD}.",
    f"Umm, {WAKE_WORD}?",
    f"{WAKE_WORD}, what time is it?",
    f"Hey {WAKE_WORD}, turn on the lights.",
    f"Please, {WAKE_WORD}, stop.",
    f"I said {WAKE_WORD}!"
]

counter = 1

print(f"Found {len(voice_models)} voices. Starting generation...")

for model_path in voice_models:
    model_name = os.path.basename(model_path).replace('.onnx', '')
    print("Using voice model:", model_name)
    for phrase in phrases:
        for variation in range(3):
            output_filename = os.path.join(OUTPUT_DIR, f"tts_{model_name}_{counter}.wav")
            
            command = f'echo "{phrase}" | piper --model {model_path} --output_file {output_filename}'
            
            subprocess.run(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            if counter % 50 == 0:
                print(f"Generated {counter} samples so far...")
                
            counter += 1

print(f"DONE! Generated {counter - 1} positive samples in {OUTPUT_DIR}")