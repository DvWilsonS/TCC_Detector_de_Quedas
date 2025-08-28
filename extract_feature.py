import numpy as np
from scipy.stats import skew, kurtosis
from scipy.signal import butter, filtfilt

def extract_features(window_data):
    """
    Extrai features mais robustas do sinal
    window_data: np.array formato (N, 6) -> colunas: ax, ay, az, gx, gy, gz
    """
    accel = window_data[:, :3]
    gyro = window_data[:, 3:]

    accel_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    # --- Filtro Passa-Baixa (suavização) ---
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 5, fs=50, btype='low')  # Filtro 5 Hz
    accel_mag_filtered = filtfilt(b, a, accel_mag)
    
    # --- Features no tempo ---
    features = [
        np.mean(accel_mag_filtered),                 # accel_mag_mean (filtrado)
        np.std(accel_mag_filtered),                  # accel_mag_std (filtrado)
        np.max(accel_mag_filtered),                  # accel_mag_max (filtrado)
        np.min(accel_mag_filtered),                  # accel_mag_min (filtrado)
        np.mean(np.abs(np.diff(accel_mag_filtered))),# jerk_mean (filtrado)
        np.std(gyro_mag),                           # gyro_std
        np.max(gyro_mag),                           # gyro_max
    ]

    # --- Features de Impacto e Orientação ---
    # 1. Score de impacto (variação brusca)
    impact_score = np.max(np.diff(accel_mag_filtered)**2)
    features.append(impact_score)
    
    # 2. Ângulos de orientação (pitch e roll)
    pitch = np.arctan2(-accel[:, 0], np.sqrt(accel[:, 1]**2 + accel[:, 2]**2))
    roll = np.arctan2(accel[:, 1], accel[:, 2])
    features.extend([np.std(pitch), np.std(roll)])  # Variabilidade angular
    
    # 3. Período de queda livre (aceleração < 0.5g)
    free_fall_mask = accel_mag_filtered < 0.5
    free_fall_ratio = np.sum(free_fall_mask) / len(accel_mag_filtered)
    features.append(free_fall_ratio)
    
    # 4. Razão de variação pós-impacto
    if len(accel_mag_filtered) > 10:
        post_impact_var = np.var(accel_mag_filtered[-10:])  # Últimas amostras
    else:
        post_impact_var = 0.0
    features.append(post_impact_var)

    # --- NOVO: Imobilidade subsequente (score de repouso) ---
    if len(accel_mag_filtered) > 15:
        immobility_score = np.std(accel_mag_filtered[-15:])  # 0 ≈ parado
    else:
        immobility_score = np.std(accel_mag_filtered)
    features.append(immobility_score)

    # Skewness e Kurtosis (apenas para accel)
    from scipy.stats import skew, kurtosis
    features.append(skew(accel_mag_filtered))
    features.append(kurtosis(accel_mag_filtered))
    
    # --- Features de frequência ---
    fft_vals = np.abs(np.fft.fft(accel_mag_filtered))
    fft_half = fft_vals[:len(fft_vals)//2]
    features.extend([
        np.sum(fft_half),       # energia total
        np.argmax(fft_half),    # frequência de pico
        np.mean(fft_half),      # média da energia
        np.std(fft_half)        # variabilidade espectral
    ])

    # --- Correlação entre eixos ---
    corr_xy = np.corrcoef(accel[:,0], accel[:,1])[0,1]
    corr_xz = np.corrcoef(accel[:,0], accel[:,2])[0,1]
    corr_yz = np.corrcoef(accel[:,1], accel[:,2])[0,1]
    features.extend([corr_xy, corr_xz, corr_yz])

    return np.nan_to_num(features)

# Lista de nomes das features
FEATURE_NAMES = [
    "accel_mag_mean_filt", "accel_mag_std_filt", "accel_mag_max_filt", 
    "accel_mag_min_filt", "jerk_mean_filt", "gyro_std", "gyro_max",
    "impact_score", "pitch_std", "roll_std", "free_fall_ratio", 
    "post_impact_var", "immobility_score", "accel_skew", "accel_kurtosis",
    "fft_energy", "fft_peak", "fft_mean", "fft_std",
    "corr_xy", "corr_xz", "corr_yz"
]