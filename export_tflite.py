import tensorflow as tf
import os

MODEL_NAME = "hey_iris_model.keras"
TFLITE_NAME = "hey_iris.tflite"

print(f"Loading {MODEL_NAME}...")
model = tf.keras.models.load_model(MODEL_NAME)

print("Converting to TensorFlow Lite with 8-bit Quantization...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_NAME, 'wb') as f:
    f.write(tflite_model)

original_size = os.path.getsize(MODEL_NAME) / 1024
new_size = os.path.getsize(TFLITE_NAME) / 1024

print("=========================================")
print("CONVERSION COMPLETE!")
print(f"Original Keras Size: {original_size:.2f} KB")
print(f"New TFLite Size:     {new_size:.2f} KB")
print("=========================================")