import numpy as np
import tensorflow as tf
from src.preprocessing import preprocess_signals
import matplotlib.pyplot as plt

def interpret_prediction(prediction):
    """
    Interprets the PTB-XL model output.
    Classes (PTB-XL Superclasses):
    0: NORM (Normal)
    1: STTC (ST/T Change)
    2: CD (Conduction Disturbance)
    3: HYP (Hypertrophy)
    4: MI (Myocardial Infarction) - Critical
    """
    class_idx = np.argmax(prediction)
    confidence = prediction[class_idx] * 100
    
    status = "Unknown"
    surgery_needed = False
    criticality = "Low"
    
    if class_idx == 0:
        status = "Normal ECG"
        criticality = "Low"
        surgery_needed = False
    elif class_idx == 1:
        status = "ST/T Change (STTC)"
        criticality = "Medium"
        surgery_needed = False # Usually monitoring
    elif class_idx == 2:
        status = "Conduction Disturbance (CD)"
        criticality = "Medium"
        surgery_needed = False # Pacemaker? Not immediate surgery usually
    elif class_idx == 3:
        status = "Hypertrophy (HYP)"
        criticality = "Medium-High"
        surgery_needed = False # Long term management
    elif class_idx == 4:
        status = "CRITICAL: Myocardial Infarction (MI)"
        criticality = "HIGH"
        surgery_needed = True # Likely angioplasty/bypass
        
    return {
        "status": status,
        "criticality": criticality,
        "surgery_needed": surgery_needed,
        "confidence": confidence
    }

def analyze_sample(input_signal=None):
    # Load Model
    try:
        model = tf.keras.models.load_model('models/ecg_model_ptbxl.keras')
    except:
        print("Error: Model not found. Please run train.py first.")
        return

    # If no signal provided, generate a random one for testing logic
    if input_signal is None:
        print("No input signal provided. Generating a random synthetic sample (Test Mode)...")
        # Generate random 12-lead signal (5000 samples)
        # Shape (5000, 12)
        samples = 5000
        leads = 12
        t = np.linspace(0, 10, samples)
        input_signal = np.zeros((samples, leads))
        for i in range(leads):
            input_signal[:, i] = 0.5 * np.sin(2 * np.pi * 1 * t) + np.random.normal(0, 0.1, samples)

    # Preprocess
    # Expects (1, 5000, 12)
    if input_signal.ndim == 2:
        processed_signal = input_signal.reshape(1, 5000, 12)
    else:
        processed_signal = input_signal

    # Predict
    prediction = model.predict(processed_signal)[0]
    
    # Interpret
    result = interpret_prediction(prediction)
    
    print("\n" + "="*40)
    print("      HEART CONDITION ANALYSIS REPORT      ")
    print("="*40)
    print(f"Detected Condition: {result['status']}")
    print(f"Confidence:         {result['confidence']:.2f}%")
    print(f"Criticality:        {result['criticality']}")
    print(f"Surgery Recommended:{' YES ' if result['surgery_needed'] else ' NO '}")
    print("="*40 + "\n")
    
    # Plot (Lead I only for simplicity)
    plt.figure(figsize=(10, 4))
    plt.plot(input_signal[:, 0])
    plt.title(f"ECG Signal (Lead I) Analysis\nres: {result['status']}")
    plt.xlabel("Time samples")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('analysis_result.png')
    print("Signal plot saved to analysis_result.png")

if __name__ == "__main__":
    analyze_sample()
