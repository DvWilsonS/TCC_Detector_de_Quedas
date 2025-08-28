# Importações
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Importações dos módulos customizados
try:
    
    from preprocess import check_data_loading, enhanced_load_data
    from model_training import train_model, save_model
    from model_evaluation import evaluate_model
    from export_arduino import export_to_arduino
    from config import *
except ImportError as e:
    print(f"❌ Erro ao importar módulos: {e}")
    print("Verifique se todos os arquivos estão no mesmo diretório")
    exit(1)

def main():
    print("=== SISTEMA DE DETECÇÃO DE QUEDAS ===\n")
    
    # 1. Carregamento de dados
    print("1. Carregando dados...")
    check_data_loading(DATA_PATH)
    X, y, feature_names = enhanced_load_data(DATA_PATH)
    
    # 2. Divisão treino/teste
    print("2. Dividindo dados em treino/teste...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    
    print(f"   Treino: {X_train.shape[0]} amostras")
    print(f"   Teste: {X_test.shape[0]} amostras")
    print(f"   Features: {X_train.shape[1]}\n")
    
    # 3. Treinamento do modelo
    print("3. Treinando modelo...")
    model, base_model, scaler, selector, selected_indices = train_model(X_train, y_train, feature_names)
    
    # 4. Salvamento do modelo
    print("4. Salvando modelo...")
    save_model(model, scaler, selector, MODELS_PATH)
    
    # 5. Pré-processamento dos dados de teste para avaliação
    print("5. Preparando dados para avaliação...")
    X_train_sel = selector.transform(scaler.transform(X_train))  # Também para treino
    X_test_sel = selector.transform(scaler.transform(X_test))
    
    # 6. Avaliação
    print("6. Avaliando modelo...")
    optimal_thresh, report = evaluate_model(
        model=model,
        X_train=X_train_sel,  # Usar dados transformados
        y_train=y_train,
        X_test=X_test_sel,    # Usar dados transformados  
        y_test=y_test,
        feature_names=feature_names
    )
    
    # 7. Exportação para Arduino
    print("7. Exportando para Arduino...")
    
    # Para modelos calibrados, pega o modelo base
    if hasattr(base_model, 'base_estimator'):
        model_for_export = base_model.base_estimator
    else:
        model_for_export = base_model
    # Verifica se o modelo tem coeficientes
    if not hasattr(model_for_export, 'coef_'):
        print("❌ Modelo não tem coeficientes. Extraindo do modelo calibrado...")
        # Alternativa: treinar o base_model com os mesmos dados
        base_model = LogisticRegression(**model_for_export.get_params())
        base_model.fit(selector.transform(scaler.transform(X_train)), y_train)
        model_for_export = base_model

    export_to_arduino(
        model=model_for_export, 
        scaler=scaler, 
        feature_names=feature_names, 
        selected_indices=selected_indices,
        optimal_thresh=0.6,
        output_path=ARDUINO_OUTPUT_PATH
    )

    print("\n" + "="*50)
    print("✅ PROCESSO CONCLUÍDO COM SUCESSO!")
    print("="*50)
    print(f"📊 Modelo treinado com {X_train_sel.shape[1]} features")
    print(f"🎯 Threshold recomendado: {optimal_thresh:.3f}")
    print(f"💾 Arquivos salvos em: {MODELS_PATH}/")
    print(f"📱 Código Arduino em: {ARDUINO_OUTPUT_PATH}/")
    print("="*50)

if __name__ == "__main__":
    # Configuração para melhor visualização de arrays no numpy
    np.set_printoptions(precision=4, suppress=True)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Execução interrompida pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()