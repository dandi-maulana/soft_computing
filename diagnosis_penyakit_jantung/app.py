import matplotlib
matplotlib.use('Agg') # Backend non-interaktif
import matplotlib.pyplot as plt
import io
import base64
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# --- DATA PROBABILITAS (CPT) DARI MODUL ---
# Referensi Dokumen [cite: 159-174] untuk P(Jantung | Merokok, Usia)
# Referensi Dokumen [cite: 190-198] untuk P(Gejala | Jantung)

class HeartBayesianNet:
    def __init__(self):
        # 1. Tabel Probabilitas Penyakit Jantung (Node H)
        # Berdasarkan Parent: Merokok (S) dan Usia (A)
        # Format Key: (Merokok_Ya?, Usia_Tua?) -> Probabilitas Jantung YA
        self.cpt_heart = {
            (True, True):   0.70,  # [cite: 165] Merokok=Ya, Usia=Tua
            (True, False):  0.40,  # [cite: 168] Merokok=Ya, Usia=Muda
            (False, True):  0.25,  #  Merokok=Tidak, Usia=Tua
            (False, False): 0.05   # [cite: 174] Merokok=Tidak, Usia=Muda
        }

        # 2. Tabel Probabilitas Gejala (Evidence Nodes)
        # Format: {'Nama_Gejala': {Jantung_Ya: Prob, Jantung_Tidak: Prob}}
        self.cpt_symptoms = {
            'nyeri_dada': {
                True: 0.80,   # [cite: 193] P(Nyeri|Jantung=Ya)
                False: 0.10   # [cite: 195] P(Nyeri|Jantung=Tidak)
            },
            'sesak_napas': {
                True: 0.70,   # [cite: 194] P(Sesak|Jantung=Ya)
                False: 0.15   # [cite: 196] P(Sesak|Jantung=Tidak)
            },
            'lelah': {
                True: 0.60,   # [cite: 197] P(Lelah|Jantung=Ya)
                False: 0.30   # [cite: 198] P(Lelah|Jantung=Tidak)
            }
        }

    def calculate_probability(self, is_smoker, is_old, symptoms):
        """
        Menghitung P(Jantung=Ya | Evidence)
        symptoms: dict berisi status True/False untuk 'nyeri_dada', 'sesak_napas', 'lelah'
        """
        
        # LANGKAH 1: Dapatkan Prior Probability P(H) berdasarkan Risk Factors (Merokok & Usia)
        # Ini adalah probabilitas awal seseorang sakit sebelum melihat gejalanya.
        p_heart_yes = self.cpt_heart[(is_smoker, is_old)]
        p_heart_no = 1.0 - p_heart_yes

        # LANGKAH 2: Hitung Likelihood P(Evidence | H)
        # Mengalikan probabilitas setiap gejala (Naive Bayes assumption untuk gejala)
        
        likelihood_yes = 1.0
        likelihood_no = 1.0

        for gejala, is_present in symptoms.items():
            prob_if_sick = self.cpt_symptoms[gejala][True]     # P(Gejala | Jantung=Ya)
            prob_if_healthy = self.cpt_symptoms[gejala][False] # P(Gejala | Jantung=Tidak)

            if is_present:
                # Jika pasien mengalami gejala ini
                likelihood_yes *= prob_if_sick
                likelihood_no *= prob_if_healthy
            else:
                # Jika pasien TIDAK mengalami gejala ini (1 - P)
                likelihood_yes *= (1.0 - prob_if_sick)
                likelihood_no *= (1.0 - prob_if_healthy)

        # LANGKAH 3: Hitung Posterior (Unnormalized)
        # P(H|E) = P(H) * P(E|H)
        posterior_yes = p_heart_yes * likelihood_yes
        posterior_no = p_heart_no * likelihood_no

        # LANGKAH 4: Normalisasi agar total probabilitas = 100%
        # P(H=Ya | E) = Post_Yes / (Post_Yes + Post_No)
        total_prob = posterior_yes + posterior_no
        
        if total_prob == 0: return 0 # Hindari pembagian nol
        
        final_probability = posterior_yes / total_prob
        return final_probability

# --- FLASK ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/diagnose', methods=['POST'])
def diagnose():
    data = request.json
    
    # Parsing Input User
    is_smoker = data.get('merokok') == 'ya'
    is_old = data.get('usia') == 'tua'
    
    input_symptoms = {
        'nyeri_dada': data.get('nyeri_dada', False),
        'sesak_napas': data.get('sesak_napas', False),
        'lelah': data.get('lelah', False)
    }
    
    # Jalankan Inferensi Bayesian
    bn = HeartBayesianNet()
    prob_sakit = bn.calculate_probability(is_smoker, is_old, input_symptoms)
    prob_sehat = 1.0 - prob_sakit
    
    # Buat Visualisasi Chart
    plt.figure(figsize=(6, 3))
    bars = plt.barh(['Sehat (Negatif)', 'Penyakit Jantung (Positif)'], 
             [prob_sehat*100, prob_sakit*100], 
             color=['#2ecc71', '#e74c3c'])
    
    plt.xlabel('Probabilitas (%)')
    plt.title('Hasil Diagnosis Bayesian Network')
    plt.xlim(0, 100)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Tambah label angka di bar
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 1, bar.get_y() + bar.get_height()/2, 
                 f'{width:.1f}%', va='center', fontweight='bold')

    # Convert ke Base64 untuk dikirim ke web
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return jsonify({
        'probabilitas_sakit': f"{prob_sakit*100:.2f}",
        'kesimpulan': "RISIKO TINGGI" if prob_sakit > 0.5 else "RISIKO RENDAH",
        'plot_url': plot_url,
        'detail_input': {
            'Faktor Risiko': f"Merokok: {'Ya' if is_smoker else 'Tidak'}, Usia: {'Tua' if is_old else 'Muda'}",
            'Gejala': ", ".join([k.replace('_', ' ').title() for k, v in input_symptoms.items() if v]) or "Tidak ada gejala"
        }
    })

if __name__ == '__main__':
    print("Menjalankan Sistem Diagnosis Jantung (Bayesian)...")
    app.run(debug=True, port=5001) # Port 5001 agar tidak bentrok dengan PSO