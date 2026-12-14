import sys
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. OZGUN SIMETRIK HARITA VE VEKTORIZE RAY-CASTING
# ==============================================================================
MAP_SIZE = 20.0  # 20x20 metrelik kapali ortam

# Harita duvarlari: [x1, y1, x2, y2]
# - Sol ve sag dikey ikiz koridorlar (x=4.5 ve x=15.5), yukaridaki altigen ada
#   ve alttaki kare blok x = 10.0 eksenine gore ayna simetriktir.
# - Yalnizca sag-ust bolgede yer alan iki duvar simetri belirsizligini cozen
#   asimetrik engellerdir.
WALLS = np.array([
    # 1. Dis sinir duvarlari (20x20 m)
    [0.0, 0.0, MAP_SIZE, 0.0],
    [MAP_SIZE, 0.0, MAP_SIZE, MAP_SIZE],
    [MAP_SIZE, MAP_SIZE, 0.0, MAP_SIZE],
    [0.0, MAP_SIZE, 0.0, 0.0],

    # 2. Simetrik dikey ikiz koridor duvarlari (x = 10.0 eksenine gore simetrik)
    [4.5, 0.0, 4.5, 13.5],         # Sol koridor ic duvari
    [15.5, 0.0, 15.5, 13.5],       # Sag koridor ic duvari

    # 3. Yukaridaki altigen ada (x = 10.0 eksenine gore simetrik)
    [8.4, 12.0, 11.6, 12.0],       # Ada alt kenari
    [8.4, 12.0, 7.2, 14.5],        # Ada sol-alt egik kenar
    [11.6, 12.0, 12.8, 14.5],      # Ada sag-alt egik kenar
    [7.2, 14.5, 8.4, 17.0],        # Ada sol-ust egik kenar
    [12.8, 14.5, 11.6, 17.0],      # Ada sag-ust egik kenar
    [8.4, 17.0, 11.6, 17.0],       # Ada ust kenari

    # 4. Altindaki kare blok (x = 10.0 eksenine gore simetrik)
    [7.5, 3.2, 12.5, 3.2],         # Kare alt kenari
    [12.5, 3.2, 12.5, 7.8],        # Kare sag kenari
    [12.5, 7.8, 7.5, 7.8],         # Kare ust kenari
    [7.5, 7.8, 7.5, 3.2],          # Kare sol kenari

    # 5. Asimetrik engeller (simetri belirsizligini cozen yapilar)
    [15.5, 13.5, 17.6, 13.5],      # Sag koridor ust cikisinda yatay engel (solda karsiligi yok)
    [16.8, 20.0, 20.0, 16.8]       # Sag-ust kosede 45 derece pah duvari (solda karsiligi yok)
])

NUM_RAYS = 24            # Sonar/LiDAR isin sayisi (K = 24)
MAX_RANGE = 8.5          # Maksimum sensor menzili (metre)
RAY_ANGLES = np.linspace(0, 2 * np.pi, NUM_RAYS, endpoint=False)


def ray_cast_batch(poses):
    """Tum parcaciklar icin 3B NumPy matris islemleriyle tek seferde isin izleme.
    poses: (M, 3) -> [x, y, theta];  donus: (M, K) beklenen mesafeler."""
    poses = np.atleast_2d(poses)
    angles = poses[:, 2:3] + RAY_ANGLES[None, :]
    dx, dy = np.cos(angles), np.sin(angles)
    px, py = poses[:, 0:1], poses[:, 1:2]

    x1 = WALLS[:, 0][None, None, :]
    y1 = WALLS[:, 1][None, None, :]
    x2 = WALLS[:, 2][None, None, :]
    y2 = WALLS[:, 3][None, None, :]

    denom = (x1 - x2) * dy[:, :, None] - (y1 - y2) * dx[:, :, None]
    valid_denom = np.abs(denom) > 1e-6
    safe_denom = np.where(valid_denom, denom, 1.0)

    t = ((x1 - px[:, :, None]) * dy[:, :, None] - (y1 - py[:, :, None]) * dx[:, :, None]) / safe_denom
    u = -((x1 - x2) * (y1 - py[:, :, None]) - (y1 - y2) * (x1 - px[:, :, None])) / safe_denom

    hit = valid_denom & (t >= 0.0) & (t <= 1.0) & (u > 0.0)
    distances = np.min(np.where(hit, u, MAX_RANGE), axis=2)
    return np.clip(distances, 0.0, MAX_RANGE)


# ==============================================================================
# 2. MCL ALGORITMASININ 4 CEKIRDEK FONKSIYONU
# ==============================================================================

def initialize_particles(num_particles):
    """GOREV 1: Harita icinde uniform rastgele M adet parcacik (x, y, theta) olusturur.
    Bayes filtresinde bu, t=0 anindaki inanc dagilimini (bel(x_0)) uniform secmeye karsilik gelir."""
    particles = np.zeros((num_particles, 3))
    particles[:, 0] = np.random.uniform(0.5, MAP_SIZE - 0.5, size=num_particles)
    particles[:, 1] = np.random.uniform(0.5, MAP_SIZE - 0.5, size=num_particles)
    particles[:, 2] = np.random.uniform(-np.pi, np.pi, size=num_particles)
    return particles


def motion_model(particles, u, motion_noise):
    """GOREV 2: Hareket guncellemesi (Prediction). p(x_t | u_t, x_{t-1}) dagilimindan ornekler.
    Odometri komutuna Gauss gurultusu eklenir, aci [-pi, pi) araliginda sarilir."""
    num_particles = len(particles)
    v, omega = u
    sigma_v, sigma_omega = motion_noise

    v_noisy = v + np.random.normal(0.0, sigma_v, size=num_particles)
    omega_noisy = omega + np.random.normal(0.0, sigma_omega, size=num_particles)

    theta = np.arctan2(
        np.sin(particles[:, 2] + omega_noisy),
        np.cos(particles[:, 2] + omega_noisy)
    )
    x = np.clip(particles[:, 0] + v_noisy * np.cos(theta), 0.2, MAP_SIZE - 0.2)
    y = np.clip(particles[:, 1] + v_noisy * np.sin(theta), 0.2, MAP_SIZE - 0.2)

    return np.column_stack((x, y, theta))


def sensor_model(particles, z_real, sensor_sigma):
    """GOREV 3: Sensor modeli (Correction). Her parcacigin olcum olasiligini log-olasilik
    olarak hesaplar; log-toplamin maksimumu cikarilarak (Log-Sum-Exp) underflow onlenir."""
    z_pred = ray_cast_batch(particles)                 # (M, K) beklenen olcumler
    diff = z_real[None, :] - z_pred
    log_weights = -0.5 * np.sum((diff / sensor_sigma) ** 2, axis=1)

    max_log_w = np.max(log_weights)
    weights = np.exp(log_weights - max_log_w)          # en iyi parcacik icin exp(0) = 1
    weight_sum = np.sum(weights)

    if weight_sum <= 0.0 or np.isnan(weight_sum):
        return np.ones(len(particles)) / len(particles)

    return weights / weight_sum


def resample(particles, weights, inject_ratio=0.02):
    """GOREV 4: Low-variance (sistematik) resampling + %2 Augmented MCL rastgele enjeksiyon.
    Secim searchsorted ile yapildigindan karmasiklik O(M log M)'dir."""
    num_particles = len(particles)
    num_random = int(num_particles * inject_ratio)
    num_sampled = num_particles - num_random

    positions = (np.random.uniform(0.0, 1.0) + np.arange(num_sampled)) / num_sampled
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.0
    indexes = np.searchsorted(cumulative_sum, positions)
    resampled_particles = particles[indexes].copy()

    if num_random > 0:
        resampled_particles = np.vstack((resampled_particles, initialize_particles(num_random)))

    return resampled_particles


# ==============================================================================
# 3. ANA SIMULASYON, GORSELLESTIRME VE RAPOR CIKTILARI
# ==============================================================================
def draw_frame(ax, particles, robot_pose, est_x, est_y, true_path, est_path, z_real, title):
    ax.clear()
    for w in WALLS:
        ax.plot([w[0], w[2]], [w[1], w[3]], color='#0f172a', lw=3)

    ax.scatter(particles[:, 0], particles[:, 1], c='#2563eb', s=12, alpha=0.45,
               label='Parcaciklar (Hipotezler)')
    ax.quiver(particles[::6, 0], particles[::6, 1],
              np.cos(particles[::6, 2]), np.sin(particles[::6, 2]),
              color='#1d4ed8', alpha=0.45, scale=25, width=0.003)

    tp = np.array(true_path)
    if len(tp) > 1:
        ax.plot(tp[:, 0], tp[:, 1], 'r--', lw=1.6, alpha=0.85, label='Gercek Rota')
    if len(est_path) > 1:
        ep = np.array(est_path)
        ax.plot(ep[:, 0], ep[:, 1], 'g-', lw=2.0, alpha=0.85, label='MCL Tahmin Rotasi')

    if z_real is not None:
        for i, angle in enumerate(RAY_ANGLES):
            r_ang = robot_pose[2] + angle
            ax.plot([robot_pose[0], robot_pose[0] + z_real[i] * np.cos(r_ang)],
                    [robot_pose[1], robot_pose[1] + z_real[i] * np.sin(r_ang)],
                    color='#ef4444', lw=0.7, alpha=0.15)

    ax.plot(robot_pose[0], robot_pose[1], 'ro', markersize=10, label='Gercek Robot')
    ax.plot(est_x, est_y, 'go', markersize=9, label='MCL Tahmini')

    ax.set_xlim(-0.5, MAP_SIZE + 0.5)
    ax.set_ylim(-0.5, MAP_SIZE + 0.5)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.legend(loc='lower left', fontsize=8)


def run_simulation(num_particles=800, sensor_sigma=2.0, seed=19):
    np.random.seed(seed)
    MOTION_NOISE = [0.06, 0.04]  # [sigma_v (m), sigma_omega (rad)]

    # Robot sol koridorun ortasinda (x=2.25) kuzeye bakarak baslar
    robot_pose = np.array([2.25, 1.5, np.pi / 2])
    particles = initialize_particles(num_particles)

    true_path = [robot_pose[:2].copy()]
    est_path = []
    pos_errors = []

    fig, ax = plt.subplots(figsize=(8, 8))

    # Adim 0: global belirsizlik
    est_x0, est_y0 = np.mean(particles[:, 0]), np.mean(particles[:, 1])
    draw_frame(ax, particles, robot_pose, est_x0, est_y0, true_path, est_path, None,
               "Adim 0: Global Belirsizlik (Rastgele Dagilim)")
    fig.savefig("asama1_baslangic.png", dpi=150)

    # Slalom rotasi: once sol koridor, ada ve kare etrafinda dolasma
    commands = (
        [(0.45, 0.0)] * 35 +     # 1. Sol koridorda kuzeye ilerle
        [(0.16, -0.157)] * 10 +  # 2. Doguya 90 derece don
        [(0.40, 0.0)] * 4 +      # 3. Altigen adanin ustunden doguya ilerle
        [(0.16, -0.157)] * 10 +  # 4. Guneye 90 derece don
        [(0.45, 0.0)] * 14 +     # 5. Altigen adanin sol yanindan guneye in
        [(0.16, 0.157)] * 10 +   # 6. Doguya 90 derece don
        [(0.45, 0.0)] * 11 +     # 7. Ada ile karenin arasindan doguya gec
        [(0.16, -0.157)] * 10 +  # 8. Guneye 90 derece don
        [(0.45, 0.0)] * 15 +     # 9. Karenin sag yanindan guneye in
        [(0.16, -0.157)] * 10 +  # 10. Batiya 90 derece don
        [(0.45, 0.0)] * 13       # 11. Karenin altindan batiya ilerle
    )

    for step, (v, omega) in enumerate(commands):
        # 1. Gercek robot hareketi (kayma gurultusuyle)
        robot_pose[2] += omega + np.random.normal(0, 0.01)
        robot_pose[0] += (v + np.random.normal(0, 0.02)) * np.cos(robot_pose[2])
        robot_pose[1] += (v + np.random.normal(0, 0.02)) * np.sin(robot_pose[2])
        true_path.append(robot_pose[:2].copy())

        # 2. Gurultulu sensor olcumu (simule edilmis)
        z_real = ray_cast_batch(robot_pose)[0] + np.random.normal(0, 0.12, NUM_RAYS)

        # 3. MCL adimlari
        particles = motion_model(particles, [v, omega], MOTION_NOISE)
        weights = sensor_model(particles, z_real, sensor_sigma)
        particles = resample(particles, weights)

        # Tahmin: parcacik bulutunun ortalamasi
        est_x, est_y = np.mean(particles[:, 0]), np.mean(particles[:, 1])
        if np.std(particles[:, 0]) < 1.5:
            est_path.append([est_x, est_y])
        pos_error = np.linalg.norm(robot_pose[:2] - np.array([est_x, est_y]))
        pos_errors.append(pos_error)

        # Adim 4: iki ikiz koridordaki parcacik sayisi (rapordaki Sekil 2 icin)
        if step + 1 == 4:
            n_left = int(np.sum(particles[:, 0] < 10.0))
            n_right = int(np.sum(particles[:, 0] >= 10.0))
            print(f"[Adim 4] Sol yarim: {n_left} parcacik, Sag yarim: {n_right} parcacik")
            print(f"[Adim 4] Ortalama tahmin (x, y) = ({est_x:.2f}, {est_y:.2f}), hata = {pos_error:.2f} m")

        title = f"MCL Simulasyonu | Adim: {step+1}/{len(commands)} | Konum Hatasi: {pos_error:.2f} m"
        draw_frame(ax, particles, robot_pose, est_x, est_y, true_path, est_path, z_real, title)

        if step + 1 == 4:
            fig.savefig("asama2_simetri.png", dpi=150)
        if step + 1 == len(commands):
            fig.savefig("asama3_yakinsama.png", dpi=150)

        plt.pause(0.03)

    print(f"[Son] Adim {len(commands)}: konum hatasi = {pos_errors[-1]:.2f} m")

    # Konum hatasinin zamanla degisimi (rubrik: konum hatasi gosterilmeli)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(range(1, len(pos_errors) + 1), pos_errors, color='#b91c1c', lw=1.8)
    ax2.set_xlabel('Adim')
    ax2.set_ylabel('Konum hatasi (m)')
    ax2.set_title('Konum hatasinin adimlara gore degisimi')
    ax2.grid(True, linestyle=':', alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(f"konum_hatasi_M{num_particles}_s{sensor_sigma}.png", dpi=150)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    # Kullanim: python mcl_simulasyon.py [M] [sigma_z] [seed]
    # Ornek:    python mcl_simulasyon.py 60 2.0 19
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 19
    run_simulation(num_particles=M, sensor_sigma=SIGMA, seed=SEED)