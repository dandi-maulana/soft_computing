import matplotlib
matplotlib.use('Agg') # Backend non-interaktif
import matplotlib.pyplot as plt
import numpy as np
import io
import base64
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# --- LOGIKA MARKOV CHAIN ---

class CreditMarkovModel:
    def __init__(self):
        # Definisi State
        self.states = ['Lancar', 'Kurang Lancar', 'Macet', 'Write-off']
        
        # Matriks Transisi P (Sesuai Dokumen )
        # Baris = Dari (Current State), Kolom = Ke (Next State)
        # Urutan: Lancar, K.Lancar, Macet, Write-off
        self.P = np.array([
            [0.85, 0.12, 0.03, 0.00],  # Dari Lancar
            [0.40, 0.30, 0.30, 0.00],  # Dari Kurang Lancar
            [0.00, 0.10, 0.70, 0.20],  # Dari Macet
            [0.00, 0.00, 0.00, 1.00]   # Dari Write-off (Absorbing State)
        ])

    def predict_future(self, start_state_index, months):
        """
        Menghitung distribusi probabilitas setelah n-bulan.
        Rumus: Pi_n = Pi_0 * P^n
        """
        # 1. Tentukan State Awal Vector (Pi_0)
        # Misal start 'Kurang Lancar' (index 1) -> [0, 1, 0, 0]
        pi_0 = np.zeros(4)
        pi_0[start_state_index] = 1.0
        
        # 2. Hitung Matriks P pangkat n (P^n)
        P_n = np.linalg.matrix_power(self.P, months)
        
        # 3. Hitung Distribusi Akhir
        pi_n = np.dot(pi_0, P_n)
        
        return pi_n

    def generate_trend_chart(self, start_state_index, duration=12):
        """
        Membuat grafik tren perubahan probabilitas dari bulan 0 s.d bulan ke-duration
        """
        history = []
        pi_current = np.zeros(4)
        pi_current[start_state_index] = 1.0
        
        history.append(pi_current.copy())
        
        # Loop simulasi bulan ke-1 sampai bulan ke-duration
        for _ in range(duration):
            pi_current = np.dot(pi_current, self.P)
            history.append(pi_current.copy())
            
        history = np.array(history) # Shape: (duration+1, 4)
        
        # Plotting
        months = range(len(history))
        plt.figure(figsize=(7, 4))
        
        colors = ['#27ae60', '#f1c40f', '#e67e22', '#c0392b'] # Hijau, Kuning, Oranye, Merah
        
        for i, state_name in enumerate(self.states):
            plt.plot(months, history[:, i] * 100, label=state_name, color=colors[i], linewidth=2, marker='o', markersize=4)
            
        plt.title(f'Proyeksi Perubahan Status Kredit ({duration} Bulan)')
        plt.xlabel('Bulan ke-')
        plt.ylabel('Probabilitas (%)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()

        # Save to base64
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        return base64.b64encode(img.getvalue()).decode()

# --- FLASK ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    # Input dari user
    start_state_idx = int(data.get('state_index')) # 0, 1, 2, atau 3
    months = int(data.get('months', 3))
    
    model = CreditMarkovModel()
    
    # 1. Hitung Hasil Akhir (Bulan ke-n)
    final_dist = model.predict_future(start_state_idx, months)
    
    # 2. Buat Grafik Tren
    plot_url = model.generate_trend_chart(start_state_idx, duration=months+2) # +2 biar grafiknya agak panjang
    
    # Format hasil untuk JSON
    result_dict = {}
    for i, state in enumerate(model.states):
        result_dict[state] = round(final_dist[i] * 100, 2)
        
    return jsonify({
        'bulan': months,
        'distribusi': result_dict,
        'plot_url': plot_url,
        'analisis': f"Setelah {months} bulan, probabilitas nasabah menjadi MACET adalah {result_dict['Macet']}%"
    })

if __name__ == '__main__':
    print("Menjalankan Prediksi Kredit (Markov Chain)...")
    app.run(debug=True, port=5002) # Port 5002