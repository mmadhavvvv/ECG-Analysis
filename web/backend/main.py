import sys
import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import io
import pandas as pd

# Add project root to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.analyze import interpret_prediction

app = FastAPI(title="ECG Criticality Analysis API (PTB-XL)")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model Overlay (PTB-XL)
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../../models/ecg_model_ptbxl.keras')
model = None

@app.on_event("startup")
async def load_model():
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        content = await file.read()
        
        # Parse CSV with pandas (more robust for multi-column)
        try:
            # Try reading as CSV with header
            df = pd.read_csv(io.BytesIO(content))
            # If shape is wrong, maybe no header?
            if df.shape[1] != 12:
                # content.seek(0) # stream consumed? BytesIO wrapping implies ok?
                df = pd.read_csv(io.BytesIO(content), header=None)
        except:
             # Fallback to simple numpy
             s = content.decode('utf-8')
             data = np.fromstring(s, sep=',')
             # If 1D, try to reshape if div by 12
             if len(data) % 12 == 0:
                 df = pd.DataFrame(data.reshape(-1, 12))
             else:
                 raise ValueError("Data cannot be reshaped to 12 leads")

        data = df.values
        
        # We need (5000, 12)
        # If input has different length, pad/truncate
        target_len = 5000
        current_len = data.shape[0]
        leads = data.shape[1]
        
        if leads > 12:
            print(f"Warning: Got {leads} leads, slicing first 12.")
            data = data[:, :12]
            leads = 12
        elif leads < 12:
             # Maybe (12, N)? Transpose
             if current_len == 12:
                 data = data.T
                 current_len = data.shape[0]
                 leads = data.shape[1]
             else:
                 raise ValueError(f"Expected 12 leads, got {leads}")

        if current_len > target_len:
            data = data[:target_len, :]
        elif current_len < target_len:
            # Pad with zeros
            padding = np.zeros((target_len - current_len, 12))
            data = np.vstack((data, padding))
            
        # Reshape for model (1, 5000, 12)
        processed_signal = data.reshape(1, 5000, 12)
        
        prediction = model.predict(processed_signal)[0]
        result = interpret_prediction(prediction)
        
        # Send back Lead I for visualization (first column)
        lead_i = data[:, 0].tolist()
        # Downsample for chart speed if needed? 5000 pts is fine for modern browsers.
        
        return {
            "status": result["status"],
            "criticality": result["criticality"],
            "surgery_needed": bool(result["surgery_needed"]),
            "confidence": float(result["confidence"]),
            "signal_preview": lead_i 
        }

    except Exception as e:
        print(e)
        raise HTTPException(status_code=400, detail=f"Error processing file: {str(e)}")

# Mount static files
frontend_path = os.path.join(os.path.dirname(__file__), '../frontend')
if not os.path.exists(frontend_path):
    os.makedirs(frontend_path)

app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
