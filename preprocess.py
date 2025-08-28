import pandas as pd
import numpy as np
import os
from config import *
from extract_feature import extract_features

# 1. Carregar e processar dados com features avançadas

def check_data_loading(base_path):
    fall_types = {'forward': 0, 'backward': 0, 'lateral': 0}
    non_fall = 0
    
    for category in os.listdir(base_path):
        category_path = os.path.join(base_path, category)
        if not os.path.isdir(category_path):
            continue
            
        for file in os.listdir(category_path):
            if file.endswith('.csv'):
                activity = file.split('_')[0].lower()  # Normaliza para lowercase
                if activity in fall_types:
                    fall_types[activity] += 1
                else:
                    non_fall += 1
    
    print("\n=== Distribuição Real dos Arquivos ===")
    print("Quedas:")
    for k, v in fall_types.items():
        print(f"{k}: {v} arquivos")
    print(f"\nNão-quedas: {non_fall} arquivos")

def enhanced_load_data(base_path, window_size=75, overlap=0.9, augmentation_factor=1):
    features = []
    labels = []
    fall_counts = {'forward': 0, 'backward': 0, 'lateral': 0}
    non_fall_count = 0
    
    for category in os.listdir(base_path):
        category_path = os.path.join(base_path, category)
        if not os.path.isdir(category_path):
            continue
            
        for file in os.listdir(category_path):
            if file.endswith('.csv'):
                file_path = os.path.join(category_path, file)
                try:
                    df = pd.read_csv(file_path, on_bad_lines='skip')
                    
                    # Verificação de colunas
                    required_cols = ['accel_x','accel_y','accel_z','gyro_x','gyro_y','gyro_z']
                    if not all(col in df.columns for col in required_cols):
                        continue

                    # Conversão para numérico com tratamento de erros
                    for col in required_cols:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    df = df.dropna(subset=required_cols)
                    
                    if len(df) < window_size:
                        continue
                    # Processamento por janelas
                    step = int(window_size * (1 - overlap))
                    for i in range(0, len(df) - window_size + 1, step):
                        window = df.iloc[i:i+window_size]
                        window_data = window[required_cols].values
                        
                        # Verifica se é uma queda
                        activity = file.split('_')[0].lower()
                        is_fall = activity in fall_counts
                        
                        if is_fall:
                            # Aplica aumento de dados para quedas
                            augmented_windows = augment_fall_data(window_data, augmentation_factor)
                            for aug_window in augmented_windows:
                                features.append(extract_features(aug_window))
                                labels.append(1)
                                fall_counts[activity] += 1
                        else:
                            # Atividades normais sem aumento
                            features.append(extract_features(window_data))
                            labels.append(0)
                            non_fall_count += 1
                            
                except Exception as e:
                    print(f"Erro em {file_path}: {str(e)}")
                    continue
    
    feature_names = [
    "accel_mag_mean_filt", "accel_mag_std_filt", "accel_mag_max_filt", "accel_mag_min_filt",
    "jerk_mean_filt", "gyro_std", "gyro_max",
    "impact_score", "pitch_std", "roll_std", "free_fall_ratio", "post_impact_var",
    "immobility_score", "accel_skew", "accel_kurtosis",
    "fft_energy", "fft_peak", "fft_mean", "fft_std",
    "corr_xy", "corr_xz", "corr_yz"
    ]
    
    return np.array(features), np.array(labels), feature_names

def augment_fall_data(window, augmentation_factor=3):
    """More conservative augmentation preserving physical constraints"""
    augmented_windows = []
    window_size = window.shape[0]
    
    for _ in range(augmentation_factor):
        aug_window = window.copy()
        
        # 1. Small sensor noise
        noise = np.random.normal(0, 0.02, aug_window.shape)
        aug_window += noise
        
        # 2. Mild time warping (preserve impact point)
        if np.random.rand() > 0.7:
            warp_factor = np.random.uniform(0.9, 1.1)
            new_length = int(window_size * warp_factor)
            old_indices = np.arange(window_size)
            new_indices = np.linspace(0, window_size-1, new_length)
            
            for col in range(6):
                aug_window[:, col] = np.interp(
                    old_indices,
                    new_indices,
                    np.interp(new_indices, old_indices, aug_window[:, col]))
        
        # 3. Physical constraints
        # Acceleration limits
        aug_window[:, :3] = np.clip(aug_window[:, :3], -4, 4)  # ±4g
        # Gyro limits
        aug_window[:, 3:] = np.clip(aug_window[:, 3:], -8, 8)  # ±8 rad/s
        
        augmented_windows.append(aug_window)
    
    return augmented_windows
