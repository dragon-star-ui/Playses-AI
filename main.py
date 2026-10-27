import os
import pickle
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

# Nama file yang harus sama persis dengan yang kamu upload ke GitHub
MODEL_PATH = "playses_ai_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"  # Ubah jika format tokenizer-mu berbeda (misal .json)

model = None
tokenizer = None
MAX_LEN = 50  # Sesuaikan dengan maxlen yang kamu pakai saat training di Colab

@app.on_event("startup")
def load_assets():
    global model, tokenizer
    
    # 1. Load Model Keras
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            print("Model Playses-AI berhasil dimuat!")
        except Exception as e:
            print(f"Gagal memuat model: {e}")
            
    # 2. Load Tokenizer
    if os.path.exists(TOKENIZER_PATH):
        try:
            with open(TOKENIZER_PATH, "rb") as handle:
                tokenizer = pickle.load(handle)
            print("Tokenizer berhasil dimuat!")
        except Exception as e:
            print(f"Gagal memuat tokenizer: {e}")

class PromptRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"status": "Playses-AI Server Online", "studio": "Playses Studio"}

@app.post("/predict")
def predict(request: PromptRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model atau Tokenizer belum siap di server.")
    
    try:
        # Proses teks input menggunakan tokenizer
        seq = tokenizer.texts_to_sequences([request.text])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
        
        # Prediksi menggunakan model Keras
        prediction = model.predict(padded)
        
        # Ubah hasil prediksi ke bentuk list biasa agar bisa dikirim via JSON
        result_list = prediction.tolist()
        
        return {
            "input_received": request.text,
            "prediction": result_list
        }
    except Exception as t_err:
        raise HTTPException(status_code=500, detail=f"Error saat inferensi: {str(t_err)}")
