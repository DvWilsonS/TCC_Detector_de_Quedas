import numpy as np
import joblib
import os

def export_to_arduino(model, scaler, feature_names, selected_indices=None, 
                     optimal_thresh=0.5, impact_thresh=1.5,
                     output_path="arduino_esp32_output",
                     base_name="FallDetectorLR"):
    """
    Exporta modelo para código Arduino compatível com ESP32
    com suporte a pré-filtro de impacto.
    """
    
    os.makedirs(output_path, exist_ok=True)
    
    if hasattr(model, 'coef_') and model.coef_ is not None:
        coef = model.coef_[0].astype(np.float32)
        intercept = float(model.intercept_[0]) if hasattr(model, 'intercept_') else 0.0
    else:
        raise ValueError("Modelo não tem coeficientes para exportação")
    
    if selected_indices is not None:
        scaler_mean_sel = scaler.mean_[selected_indices].astype(np.float32)
        scaler_scale_sel = scaler.scale_[selected_indices].astype(np.float32)
        #coef = coef[selected_indices]
        num_features = len(selected_indices)
    else:
        scaler_mean_sel = scaler.mean_.astype(np.float32)
        scaler_scale_sel = scaler.scale_.astype(np.float32)
        num_features = len(scaler_mean_sel)
    
    if np.any(np.isnan(coef)) or np.any(np.isinf(coef)):
        coef = np.nan_to_num(coef)
    
    # ==== HEADER (.h) ====
    header_path = os.path.join(output_path, f"{base_name}.h")
    with open(header_path, "w") as f:
        f.write("#pragma once\n\n")
        f.write("#include <math.h>\n\n")
        f.write(f"extern const float SCALER_MEAN[{num_features}];\n")
        f.write(f"extern const float SCALER_SCALE[{num_features}];\n")
        f.write("float rf_predict_proba(const float *features);\n")
        f.write("bool rf_predict(const float *features);\n")
        f.write(f"const int NUM_FEATURES = {num_features};\n")
    
    # ==== IMPLEMENTAÇÃO (.cpp) ====
    cpp_path = os.path.join(output_path, f"{base_name}.cpp")
    with open(cpp_path, "w") as f:
        f.write(f'#include "{base_name}.h"\n')
        f.write("#include <math.h>\n\n")
        
        # Scaler mean
        f.write("// ===== SCALER MEAN =====\n")
        f.write(f"const float SCALER_MEAN[{num_features}] = {{\n    ")
        f.write(", ".join(f"{m:.8f}f" for m in scaler_mean_sel))
        f.write("\n};\n\n")
        
        # Scaler scale
        f.write("// ===== SCALER SCALE =====\n")
        f.write(f"const float SCALER_SCALE[{num_features}] = {{\n    ")
        f.write(", ".join(f"{s:.8f}f" for s in scaler_scale_sel))
        f.write("\n};\n\n")
        
        # Constantes
        f.write("// ===== PARÂMETROS =====\n")
        f.write(f"#define IMPACT_THRESHOLD {impact_thresh:.2f}f   // pico mínimo de aceleração (g)\n")
        f.write(f"#define MODEL_THRESHOLD {optimal_thresh:.2f}f   // threshold do classificador\n\n")
        
        # Função proba
        f.write("// ===== LOGISTIC REGRESSION MODEL =====\n")
        f.write("float rf_predict_proba(const float *features) {\n")
        f.write("    float normalized_features[NUM_FEATURES];\n")
        f.write("    for (int i = 0; i < NUM_FEATURES; i++) {\n")
        f.write("        normalized_features[i] = (features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];\n")
        f.write("    }\n\n")
        
        f.write(f"    float score = {intercept:.8f}f;\n")
        for i, c in enumerate(coef):
            sign = "+" if c >= 0 else "-"
            f.write(f"    score {sign}= normalized_features[{i}] * {abs(c):.8f}f;\n")
        
        f.write("\n    if (score > 10.0f) return 0.9999f;\n")
        f.write("    if (score < -10.0f) return 0.0001f;\n")
        f.write("    return 1.0f / (1.0f + expf(-score));\n")
        f.write("}\n\n")
        
        # Função predict com pré-filtro
        f.write("// ===== PREDICT COM PRÉ-FILTRO =====\n")
        f.write("bool rf_predict(const float *features) {\n")
        f.write("    if (features[0] < IMPACT_THRESHOLD) {\n")
        f.write("        return false;\n")
        f.write("    }\n")
        f.write("    float prob = rf_predict_proba(features);\n")
        f.write("    return prob > MODEL_THRESHOLD;\n")
        f.write("}\n")

    # 3. ARQUIVO DE CONFIGURAÇÃO
    config_path = os.path.join(output_path, "arduino_config.h")
    with open(config_path, "w") as f:
        f.write("// Configurações do modelo para Arduino\n")
        f.write(f"#define PREDICTION_THRESHOLD {optimal_thresh}f\n")
        f.write(f"#define NUM_FEATURES {num_features}\n")
        if selected_indices is not None:
            selected_feature_names = [feature_names[i] for i in selected_indices]
            f.write("// Features usadas: " + ", ".join(selected_feature_names) + "\n")
        else:
            f.write("// Todas as features usadas\n")

    # 4. INFORMAÇÕES DE DEBUG
    print("\n=== INFORMAÇÕES DO MODELO ===")
    print(f"Intercept: {intercept:.8f}")
    print(f"Coefficients: {coef}")
    print(f"Número de features: {num_features}")
    
    print("\n=== CÓDIGO PARA DEBUG ===")
    print("// Normalização no Arduino:")
    print("for(int i = 0; i < NUM_FEATURES; i++) {")
    print("    normalized_features[i] = (features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];")
    print("}")

    print("\n// Cálculo do score:")
    print(f"float score = {intercept:.8f}f;")
    for i, c in enumerate(coef):
        sign = "+" #if c >= 0 else "-"
        print(f"score {sign}= normalized_features[{i}] * {abs(c):.8f}f;")

    print(f"\n✅ Arquivos exportados para {output_path}/:")
    print(f"   - {base_name}.h")
    print(f"   - {base_name}.cpp") 
    print(f"   - arduino_config.h")
    print(f"   - {num_features} features selecionadas")

def load_model_components(model_path="models"):
    """Carrega todos os componentes do modelo salvo"""
    try:
        model = joblib.load(f"{model_path}/FallDetectorLR.pkl")
        scaler = joblib.load(f"{model_path}/scaler.pkl")
        selector = joblib.load(f"{model_path}/feature_selector.pkl")
        
        # Para modelos calibrados, pega o modelo base
        if hasattr(model, 'base_estimator'):
            model = model.base_estimator
            
        return model, scaler, selector
        
    except FileNotFoundError as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        return None, None, None

# Função auxiliar para teste
def test_export():
    """Testa a exportação com dados de exemplo"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    # Modelo de exemplo
    model = LogisticRegression()
    model.coef_ = np.array([[0.5, -0.3, 1.2]])
    model.intercept_ = np.array([0.1])
    
    # Scaler de exemplo
    scaler = StandardScaler()
    scaler.mean_ = np.array([1.0, 2.0, 3.0])
    scaler.scale_ = np.array([0.5, 1.0, 1.5])
    
    # Exporta
    export_to_arduino(
        model, 
        scaler, 
        ["feature1", "feature2", "feature3"],
        selected_indices=[0, 2],  # Apenas features 0 e 2
        optimal_thresh=0.4,
        output_path="test_export"
    )

if __name__ == "__main__":
    # Teste a exportação
    test_export()