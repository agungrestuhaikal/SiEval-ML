from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Inisialisasi Aplikasi API
app = FastAPI(title="SiEval Anomaly Detection API")

# Load model AI yang udah kita latih tadi
try:
    with open('anomaly_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✅ Model Anomaly Detection berhasil dimuat!")
except FileNotFoundError:
    print("❌ Error: File anomaly_model.pkl tidak ditemukan. Run train_model.py dulu!")

# Definisikan format data (JSON) yang bakal dikirim dari Laravel
class LaporanBanjir(BaseModel):
    ketinggian_air: int
    jumlah_kk: int
    jumlah_jiwa: int
    jumlah_lansia: int
    jumlah_bayi: int
    rumah_tergenang: int

# Route/Endpoint untuk ngecek anomali
@app.post("/predict_anomaly")
def predict_anomaly(data: LaporanBanjir):
    # Ubah data JSON dari PHP jadi format tabel (DataFrame) yang dimengerti AI
    input_data = pd.DataFrame([{
        'ketinggian_air': data.ketinggian_air,
        'jumlah_kk': data.jumlah_kk,
        'jumlah_jiwa': data.jumlah_jiwa,
        'jumlah_lansia': data.jumlah_lansia,
        'jumlah_bayi': data.jumlah_bayi,
        'rumah_tergenang': data.rumah_tergenang
    }])
    
    # AI melakukan prediksi 
    # (Output Isolation Forest: 1 = Normal, -1 = Anomali)
    prediction = model.predict(input_data)[0]
    
    # Konversi hasil angka jadi Boolean biar gampang dibaca if-else di PHP
    is_anomaly = bool(prediction == -1)
    
    return {
        "status": "success",
        "is_anomaly": is_anomaly
    }