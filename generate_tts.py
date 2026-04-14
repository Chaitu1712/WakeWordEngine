import os
import shutil
import subprocess
import glob

WAKE_WORD = "Hey Iris" #<-- Change to desired Wake Word
VOICES_DIR = "./piper_voice"
OUTPUT_DIR_POSITIVES = "./data/raw_positives"
OUTPUT_DIR_NEGATIVES = "./data/raw_negatives"
OUTPUT_DIR_HARD_NEGATIVES = "./data/raw_hard_negatives"

voice_models = glob.glob(f"{VOICES_DIR}/*.onnx")
print(f"Found {len(voice_models)} voices. Starting generation...")

def generate_positives():
    os.makedirs(OUTPUT_DIR_POSITIVES, exist_ok=True)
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

    for model_path in voice_models:
        model_name = os.path.basename(model_path).replace('.onnx', '')
        print("Using voice model:", model_name)
        for phrase in phrases:
            for variation in range(3):
                output_filename = os.path.join(OUTPUT_DIR_POSITIVES, f"tts_{model_name}_{counter}.wav")
            
                command = f'echo "{phrase}" | piper --model {model_path} --output_file {output_filename}'
            
                subprocess.run(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
                if counter % 50 == 0:
                    print(f"Generated {counter} samples so far...")
                
                counter += 1

    print(f"DONE! Generated {counter - 1} positive samples in {OUTPUT_DIR_POSITIVES}")

def generate_negatives():
    os.makedirs(OUTPUT_DIR_NEGATIVES, exist_ok=True)
    phrases = [
    "Hey Irish",
    "That's a bad Virus",
    "Miley Cyrus",
    "It's a High Risk",
    "Hey, I miss you",
    "Hey Iris's",
    "Hey Irisy",
    "Hey Aris",
    "Hey Ares",
    "Hey Eris",
    "Hey Aeris",
    "Hey Ires",
    "Hey Irisen",
    "Hey Irisy",
    "Hey Iriss",
    "Hey Iras",
    "Hey Irus"
    "Hey IRS",
    "Hey Aries",
    "Hey Aeris",
    "Hey Eris",
    "Hey I really see",
    "Hey I really said",
    "Hey I really wish",
    "Hey I really miss",
    "Hey I read this",
    "Hey I wrote this",
    "Hey I remember this",
    "Hey I reset this",
    "Hiss"
    ] #<-- Change to phrases that are similar to the wake word.
    
    counter = 1

    for model_path in voice_models:
        model_name = os.path.basename(model_path).replace('.onnx', '')
        print("Using voice model:", model_name)
        for phrase in phrases:
            for variation in range(2):
                output_filename = os.path.join(OUTPUT_DIR_NEGATIVES, f"tts_{model_name}_{counter}.wav")
            
                command = f'echo "{phrase}" | piper --model {model_path} --output_file {output_filename}'
            
                subprocess.run(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
                if counter % 50 == 0:
                    print(f"Generated {counter} samples so far...")
                
                counter += 1

    print(f"DONE! Generated {counter - 1} negative samples in {OUTPUT_DIR_NEGATIVES}")

def generate_hard_negatives():

    os.makedirs(OUTPUT_DIR_HARD_NEGATIVES, exist_ok=True)
    phrases = [
    "Get coffee.",
    "Get me coffee.",
    "Get out of here.",
    "Get uhhhhh.",
    "Hey Cyrus.",
    "Play music.",
    "Slay music.",
    "Play Iris.",
    "Slay music."
    ] #<-- Change to negative phrases discovered after model has been trained.
    
    counter = 1

    for model_path in voice_models:
        model_name = os.path.basename(model_path).replace('.onnx', '')
        print("Using voice model:", model_name)
        for phrase in phrases:
            for variation in range(2):
                output_filename = os.path.join(OUTPUT_DIR_HARD_NEGATIVES, f"tts_{model_name}_{counter}.wav")
            
                command = f'echo "{phrase}" | piper --model {model_path} --output_file {output_filename}'
            
                subprocess.run(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
                if counter % 50 == 0:
                    print(f"Generated {counter} samples so far...")
                
                counter += 1

    print(f"DONE! Generated {counter - 1} negative samples in {OUTPUT_DIR_NEGATIVES}")
    

if __name__ == "__main__":
    while True:
        print("Menu")
        print("1. Generate Positives")
        print("2. Generate Negatives")
        print("3. Generate Hard Negatives")
        print("4. Exit")
        choice = input("Enter your choice : ")
        if choice == '1':
            shutil.rmtree(OUTPUT_DIR_POSITIVES) if os.path.exists(OUTPUT_DIR_POSITIVES) else None
            generate_positives()
        elif choice == '2':
            shutil.rmtree(OUTPUT_DIR_NEGATIVES) if os.path.exists(OUTPUT_DIR_NEGATIVES) else None
            generate_negatives()
        elif choice == '3':
            shutil.rmtree(OUTPUT_DIR_HARD_NEGATIVES) if os.path.exists(OUTPUT_DIR_HARD_NEGATIVES) else None
            generate_hard_negatives()
        elif choice == '4':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")