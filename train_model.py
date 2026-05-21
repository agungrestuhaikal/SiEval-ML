import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import pickle
import random

def generate_dummy_data(num_normal=2000, num_anomaly=100):
    data = []
    
    # 1. GENERATE DATA NORMAL (Logis & Wajar)
    for _ in range(num_normal):
        ketinggian_air = random.randint(0, 150)
        jumlah_kk = random.randint(10, 100)
        # Logika: 1 KK biasanya minimal 2-4 jiwa
        jumlah_jiwa = jumlah_kk * random.randint(2, 4) 
        # Logika: Rentan pasti lebih kecil dari total jiwa
        jumlah_lansia = int(jumlah_jiwa * random.uniform(0.05, 0.2)) 
        jumlah_bayi = int(jumlah_jiwa * random.uniform(0.05, 0.15))
        # Logika: Rumah tergenang proporsional dengan jumlah KK
        rumah_tergenang = int(jumlah_kk * random.uniform(0.1, 0.8))
        
        data.append([ketinggian_air, jumlah_kk, jumlah_jiwa, jumlah_lansia, jumlah_bayi, rumah_tergenang])
        
    # 2. GENERATE DATA ANOMALI (Typo / Halu)
    for _ in range(num_anomaly):
        ketinggian_air = random.randint(5, 20) # Air cetek...
        jumlah_kk = random.randint(5, 10)
        jumlah_jiwa = random.randint(1, 5) # ERROR: Jiwa lebih sedikit dari KK
        jumlah_lansia = random.randint(50, 100) # ERROR: Lansia jauh melebihi total jiwa
        jumlah_bayi = random.randint(50, 100)
        rumah_tergenang = random.randint(200, 500) # ERROR: Air cetek tapi rumah tenggelam ratusan
        
        data.append([ketinggian_air, jumlah_kk, jumlah_jiwa, jumlah_lansia, jumlah_bayi, rumah_tergenang])

    columns = ['ketinggian_air', 'jumlah_kk', 'jumlah_jiwa', 'jumlah_lansia', 'jumlah_bayi', 'rumah_tergenang']
    return pd.DataFrame(data, columns=columns)

# Eksekusi pembuatan data
print("⚙️ Membuat dataset dummy SiEval...")
df = generate_dummy_data()

# Latih Model Isolation Forest
print("🧠 Melatih AI Model (Isolation Forest)...")
# contamination=0.05 artinya kita ngasih tau AI: "Kira-kira 5% dari data ini adalah data ngaco"
model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(df)

# Save Model jadi file fisik (.pkl) biar bisa dibaca sama API
with open('anomaly_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Sukses! Model tersimpan sebagai 'anomaly_model.pkl'")