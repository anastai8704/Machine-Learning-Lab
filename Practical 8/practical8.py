# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 14:16:14 2026

@author: Lenovo
"""

import tensorflow as tf
import matplotlib.pyplot as plt

# Load dataset
dataset_path = "fruit_dataset"

img_size = (64, 64)
batch_size = 16

train_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

test_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

print("Classes:", train_data.class_names)

# Normalize pixel values
normalization = tf.keras.layers.Rescaling(1./255)

# Build CNN model
model = tf.keras.Sequential([
    normalization,

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=10
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)

print("\nCNN Results")
print("Test Accuracy:", accuracy)
print("Test Accuracy (%):", accuracy * 100)

# Plot accuracy
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Testing Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy")
plt.legend()
plt.show()