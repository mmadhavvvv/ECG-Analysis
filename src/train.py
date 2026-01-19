import os
import numpy as np
import tensorflow as tf
from src.data_loader_ptbxl import load_ptbxl_data
from src.model import create_model
import matplotlib.pyplot as plt

def train():
    # 1. Load Data
    print("Loading PTB-XL ECG data...")
    # Loading first 1000 samples if available (or whatever load_ptbxl_data decides)
    X_train, y_train, label_map = load_ptbxl_data(data_dir='data/ptbxl', sampling_rate=500)
    
    if len(X_train) == 0:
        print("No data loaded. Aborting training.")
        return

    print(f"Data ready. Training on {len(X_train)} samples.")
    print(f"Classes: {label_map}")
    
    # 2. Model
    print("Building model...")
    # Input shape: (5000, 12)
    model = create_model(input_shape=(5000, 12), num_classes=5)
    
    # 3. Train
    print("Starting training...")
    # validation_split since we didn't implement strict train/test split in loader yet
    history = model.fit(
        X_train, y_train,
        validation_split=0.2, 
        epochs=10,
        batch_size=16 # 5000x12 is large, smaller batch size
    )
    
    # 4. Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    model.save('models/ecg_model_ptbxl.keras')
    print("Model saved to models/ecg_model_ptbxl.keras")
    
    # Plot history
    plt.figure()
    plt.plot(history.history['accuracy'], label='accuracy')
    plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig('models/training_history_ptbxl.png')
    print("Training history saved to models/training_history_ptbxl.png")

if __name__ == "__main__":
    train()
