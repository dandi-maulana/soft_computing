import numpy as np
import matplotlib
matplotlib.use('Agg') # Gunakan backend non-interaktif untuk server
import matplotlib.pyplot as plt
import io
import base64
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# --- LOGIKA PARTICLE SWARM OPTIMIZATION (PSO) ---

class FactoryPSO:
    def __init__(self, n_particles, n_iterations, constraints):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        # Constraints dari input user
        self.max_time = constraints['max_time']
        self.max_material = constraints['max_material']
        self.max_storage = constraints['max_storage']
        
        # Dimensi = 3 (Produk A, B, C)
        self.dim = 3
        
        # Batas pencarian (min 0, max 50 unit per produk - asumsi kapasitas gudang)
        self.bounds_min = 0
        self.bounds_max = self.max_storage 

    def objective_function(self, positions):
        # positions adalah array shape (n_particles, 3)
        # Kolom 0=A, 1=B, 2=C
        A = positions[:, 0]
        B = positions[:, 1]
        C = positions[:, 2]

        # 1. Hitung Keuntungan (Yang ingin dimaksimalkan)
        # A=50rb, B=40rb, C=30rb
        profit = (50000 * A) + (40000 * B) + (30000 * C)

        # 2. Hitung Penggunaan Sumber Daya
        time_used = (2 * A) + (3 * B) + (1 * C)
        mat_used = (3 * A) + (2 * B) + (4 * C)
        total_units = A + B + C

        # 3. Hitung Penalty (Hukuman jika melanggar batasan)
        penalty = np.zeros(self.n_particles)
        
        # Penalty Waktu
        penalty += np.where(time_used > self.max_time, (time_used - self.max_time) * 100000, 0)
        # Penalty Bahan Baku
        penalty += np.where(mat_used > self.max_material, (mat_used - self.max_material) * 100000, 0)
        # Penalty Gudang
        penalty += np.where(total_units > self.max_storage, (total_units - self.max_storage) * 100000, 0)

        # PSO mencari nilai MINIMUM. Karena kita ingin MAX profit, 
        # kita kembalikan negatif profit ditambah penalty.
        return -(profit) + penalty

    def optimize(self):
        # Inisialisasi posisi dan kecepatan partikel secara random
        X = np.random.uniform(self.bounds_min, self.bounds_max, (self.n_particles, self.dim))
        V = np.random.uniform(-1, 1, (self.n_particles, self.dim))

        # Personal Best (Posisi terbaik tiap partikel)
        P_best = X.copy()
        P_best_scores = self.objective_function(X)

        # Global Best (Posisi terbaik dari seluruh kawanan)
        g_best_idx = np.argmin(P_best_scores)
        g_best = P_best[g_best_idx].copy()
        g_best_score = P_best_scores[g_best_idx]

        # Riwayat fitness untuk plotting
        history = []

        # Parameter PSO (Inersia, Kognitif, Sosial)
        w = 0.7   # Inertia
        c1 = 1.5  # Cognitive (memory)
        c2 = 1.5  # Social (swarm influence)

        for i in range(self.n_iterations):
            # Update Kecepatan
            r1 = np.random.rand(self.n_particles, self.dim)
            r2 = np.random.rand(self.n_particles, self.dim)
            
            V = (w * V) + (c1 * r1 * (P_best - X)) + (c2 * r2 * (g_best - X))
            
            # Update Posisi
            X = X + V
            
            # Jaga agar partikel tidak keluar batas (0 sampai max_storage)
            X = np.clip(X, self.bounds_min, self.bounds_max)

            # Evaluasi Fitness Baru
            scores = self.objective_function(X)

            # Update Personal Best
            better_mask = scores < P_best_scores
            P_best[better_mask] = X[better_mask]
            P_best_scores[better_mask] = scores[better_mask]

            # Update Global Best
            min_score_idx = np.argmin(P_best_scores)
            if P_best_scores[min_score_idx] < g_best_score:
                g_best = P_best[min_score_idx].copy()
                g_best_score = P_best_scores[min_score_idx]

            # Simpan nilai profit terbaik (positif) untuk grafik
            # Ingat: score kita negatif, jadi dikali -1 untuk display
            current_best_profit = -g_best_score
            # Jika profit < 0 (karena penalty besar), anggap 0 untuk grafik
            history.append(max(0, current_best_profit))

        return g_best, -g_best_score, history

# --- FLASK ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/run_pso', methods=['POST'])
def run_pso():
    data = request.json
    
    # Ambil parameter dari frontend
    constraints = {
        'max_time': float(data.get('max_time', 100)),
        'max_material': float(data.get('max_material', 120)),
        'max_storage': float(data.get('max_storage', 50))
    }
    
    # Konfigurasi PSO
    n_particles = 30
    n_iterations = 100
    
    pso = FactoryPSO(n_particles, n_iterations, constraints)
    best_pos, best_profit, history = pso.optimize()
    
    # Hasil (dibulatkan karena produk tidak bisa desimal)
    res_A = int(round(best_pos[0]))
    res_B = int(round(best_pos[1]))
    res_C = int(round(best_pos[2]))
    
    # Hitung ulang profit real berdasarkan nilai bulat
    real_profit = (50000 * res_A) + (40000 * res_B) + (30000 * res_C)
    
    # Cek penggunaan real
    real_time = (2 * res_A) + (3 * res_B) + (1 * res_C)
    real_mat = (3 * res_A) + (2 * res_B) + (4 * res_C)
    real_total = res_A + res_B + res_C
    
    # Buat Grafik Konvergensi
    plt.figure(figsize=(6, 4))
    plt.plot(history, color='blue', linewidth=2)
    plt.title('Konvergensi PSO (Keuntungan)')
    plt.xlabel('Iterasi')
    plt.ylabel('Keuntungan (Rp)')
    plt.grid(True)
    
    # Simpan grafik ke buffer base64
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return jsonify({
        'produksi': {'A': res_A, 'B': res_B, 'C': res_C},
        'profit': real_profit,
        'penggunaan': {
            'waktu': real_time,
            'bahan': real_mat,
            'gudang': real_total
        },
        'plot_url': plot_url
    })

if __name__ == '__main__':
    print("Menjalankan Server Optimasi Pabrik...")
    app.run(debug=True, port=5000)