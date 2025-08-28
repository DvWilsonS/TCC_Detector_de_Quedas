from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectFromModel

import joblib
import numpy as np
import os  # Adicionei para criar diretório

def train_model(X_train, y_train, feature_names):
    """
    Treina e otimiza o modelo com GridSearch
    
    Args:
        X_train: Dados de treino
        y_train: Labels de treino  
        feature_names: Lista de nomes das features
    
    Returns:
        esp_model: Modelo treinado e calibrado
        scaler: Scaler treinado
        selector: Seletor de features treinado
        selected_indices: Índices das features selecionadas
    """
    print("\n=== INICIANDO TREINAMENTO DO MODELO ===")
    print(f"Shape dos dados de treino: {X_train.shape}")

    # 1. PRÉ-PROCESSAMENTO E SELEÇÃO INICIAL DE FEATURES
    print("\n1. Pré-processamento e seleção de features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Seleção robusta com L1 (LASSO)
    selector_model = LogisticRegression(
        penalty='l1',           # Regularização L1 (seleciona features)
        solver='liblinear',     # Suporta L1
        C=0.1,                  # Força da regularização
        class_weight='balanced',
        random_state=42,
        max_iter=1000
    )

    # Ajusta o selector
    selector = SelectFromModel(selector_model, max_features=10)
    selector.fit(X_train_scaled, y_train)

    # Aplica a seleção
    X_train_sel = selector.transform(X_train_scaled)

    # Mostra features selecionadas
    selected_mask = selector.get_support()
    selected_features = np.array(feature_names)[selected_mask]
    selected_indices = np.where(selected_mask)[0]
    print(f"✅ Features selecionadas ({len(selected_features)}): {list(selected_features)}")
    print(f"📊 Índices selecionados: {selected_indices}")

    # 2. OTIMIZAÇÃO DE HIPERPARÂMETROS COM GRIDSEARCH
    print("\n2. Otimização de hiperparâmetros com GridSearch...")

    # Grade de parâmetros para busca
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],  # Valores de regularização
        'class_weight': [
            'balanced', 
            {0: 1, 1: 2},  # Peso 2x para quedas
            {0: 1, 1: 3}   # Peso 3x para quedas
        ],
        'solver': ['lbfgs', 'liblinear']  # Algoritmos compatíveis
    }

    # Configura o GridSearch
    grid_search = GridSearchCV(
        estimator=LogisticRegression(max_iter=1000, random_state=42),
        param_grid=param_grid,
        scoring='recall',    # Foca em maximizar recall (detectar quedas)
        cv=5,                # Validação cruzada 5-fold
        n_jobs=-1,           # Usa todos os cores do CPU
        verbose=1            # Mostra progresso
    )

    # Executa a busca
    print("Executando GridSearch... (pode demorar alguns minutos)")
    grid_search.fit(X_train_sel, y_train)

    # Resultados da otimização
    print(f"\n✅ Melhores parâmetros: {grid_search.best_params_}")
    print(f"🎯 Melhor recall (validação): {grid_search.best_score_:.3f}")

    # 3. TREINAMENTO DO MODELO FINAL
    print("\n3. Treinamento do modelo final...")

    # Usa os melhores parâmetros encontrados
    best_params = grid_search.best_params_
    base_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        **best_params  # Desempacota os melhores parâmetros
    )

    # Calibração de probabilidades
    esp_model = CalibratedClassifierCV(
        base_model,
        method='sigmoid',  # Calibração sigmoid (compatível com exportação)
        cv=5               # 5-fold para calibração
    )

    # Treina o modelo final
    esp_model.fit(X_train_sel, y_train)

    print("✅ Modelo treinado e calibrado com sucesso!")
    
    return esp_model, base_model, scaler, selector, selected_indices

def save_model(model, scaler, selector, path="models"):
    """Salva todos os componentes do modelo"""
    # Cria diretório se não existir
    os.makedirs(path, exist_ok=True)
    
    joblib.dump(model, f"{path}/FallDetectorRF.pkl")
    joblib.dump(scaler, f"{path}/scaler.pkl")
    joblib.dump(selector, f"{path}/feature_selector.pkl")
    
    print(f"✅ Modelo salvo em: {path}/")
    
    # Salva também os índices das features selecionadas
    selected_indices = np.where(selector.get_support())[0]
    np.savetxt(f"{path}/selected_features_idx.txt", selected_indices, fmt="%d")
    
    return True

# Função para carregar modelo (útil para avaliação posterior)
def load_model(path="models"):
    """Carrega todos os componentes do modelo salvo"""
    try:
        model = joblib.load(f"{path}/FallDetectorRF.pkl")
        scaler = joblib.load(f"{path}/scaler.pkl")
        selector = joblib.load(f"{path}/feature_selector.pkl")
        
        print("✅ Modelo carregado com sucesso!")
        return model, scaler, selector
        
    except FileNotFoundError as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        return None, None, None

# Teste da função
if __name__ == "__main__":
    # Dados de exemplo para teste
    X_train = np.random.rand(100, 20)  # 100 amostras, 20 features
    y_train = np.random.randint(0, 2, 100)  # Binary classification
    feature_names = [f"feature_{i}" for i in range(20)]
    
    # Teste do treinamento
    model, scaler, selector, indices = train_model(X_train, y_train, feature_names)
    
    # Teste do salvamento
    save_model(model, scaler, selector)