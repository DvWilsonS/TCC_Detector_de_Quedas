from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, fbeta_score, precision_recall_curve,
                            roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score, StratifiedKFold, learning_curve
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def find_optimal_threshold(y_proba, y_true, beta=2.0):
    """
    Otimiza threshold para detecção de quedas:
    - beta=2.0: Prioriza recall sobre precision (importante para quedas)
    - beta=1.0: Balanceado
    - beta=0.5: Prioriza precision
    """
    thresholds = np.linspace(0.1, 0.9, 81)
    best_score, best_t = -1, 0.5
    
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        try:
            f_beta = fbeta_score(y_true, y_pred, beta=beta)
            if f_beta > best_score:
                best_score, best_t = f_beta, t
        except:
            continue
            
    return best_t, best_score

def evaluate_model(model, X_train, y_train, X_test, y_test, feature_names):
    """
    Avaliação completa do modelo com métricas e visualizações
    
    Returns:
        optimal_thresh: Threshold ótimo encontrado
        evaluation_report: Dicionário com métricas completas
    """
    print("\n" + "="*50)
    print("AVALIAÇÃO DO MODELO OTIMIZADO")
    print("="*50)

    # Previsões e probabilidades
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # 1. ANÁLISE DE OVERFITTING DETALHADA
    print("\n=== Análise de Overfitting ===")
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    train_proba = model.predict_proba(X_train)[:, 1]

    print(f"Acurácia - Treino: {train_score:.4f}, Teste: {test_score:.4f}")
    print(f"Diferença: {abs(train_score-test_score):.4f}")

    # AUC também para detectar overfitting
    train_auc = roc_auc_score(y_train, train_proba)
    test_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC-ROC - Treino: {train_auc:.4f}, Teste: {test_auc:.4f}")

    if abs(train_score - test_score) > 0.15 or abs(train_auc - test_auc) > 0.1:
        print("\n⚠️  ATENÇÃO: Possível overfitting")
    else:
        print("\n✅ Modelo generalizando bem")

    # 2. VALIDAÇÃO CRUZADA ROBUSTA
    print("\n=== Validação Cruzada Estritamente Estratificada ===")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # Avalia múltiplas métricas na CV
    cv_recall = cross_val_score(model, X_train, y_train, cv=cv, scoring='recall')
    cv_precision = cross_val_score(model, X_train, y_train, cv=cv, scoring='precision')
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')

    print(f"Recall médio (10-fold): {np.mean(cv_recall):.3f} ± {np.std(cv_recall):.3f}")
    print(f"Precision médio (10-fold): {np.mean(cv_precision):.3f} ± {np.std(cv_precision):.3f}")
    print(f"F1-Score médio (10-fold): {np.mean(cv_f1):.3f} ± {np.std(cv_f1):.3f}")

    # 3. MÉTRICAS COMPLETAS NO TESTE
    print(f"\nAUC-ROC Teste: {roc_auc_score(y_test, y_pred_proba):.4f}")

    # 4. OTIMIZAÇÃO DE THRESHOLD
    optimal_thresh, optimal_f2 = find_optimal_threshold(y_pred_proba, y_test, beta=2.0)
    print(f"Threshold ótimo (F2-score): {optimal_thresh:.3f} (F2-score: {optimal_f2:.3f})")

    # 5. COMPARAÇÃO DETALHADA DOS THRESHOLDS
    print("\n" + "="*60)
    print("COMPARAÇÃO DE THRESHOLDS")
    print("="*60)

    evaluation_report = {}
    
    for threshold in [0.3, 0.4, 0.5, 0.6, optimal_thresh]:
        if threshold == optimal_thresh:
            print(f"\n--- THRESHOLD ÓTIMO ({threshold:.3f}) ---")
        else:
            print(f"\n--- Threshold {threshold} ---")
        
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        
        # Relatório de classificação
        report = classification_report(y_test, y_pred_thresh, 
                                      target_names=["Não Queda", "Queda"],
                                      digits=3, output_dict=True)
        print(classification_report(y_test, y_pred_thresh, 
                                   target_names=["Não Queda", "Queda"],
                                   digits=3))
        
        cm = confusion_matrix(y_test, y_pred_thresh)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"Falsos Positivos: {fp} ({fp/len(y_test)*100:.1f}%)")
        print(f"Falsos Negativos: {fn} ({fn/len(y_test)*100:.1f}%)")
        print(f"Recall (Quedas): {tp/(tp+fn):.3f}")
        print(f"Precision (Quedas): {tp/(tp+fp):.3f}")
        print("-" * 40)
        
        # Armazena no report
        evaluation_report[threshold] = {
            'classification_report': report,
            'confusion_matrix': cm,
            'false_positives': fp,
            'false_negatives': fn,
            'false_positive_rate': fp/len(y_test)*100,
            'false_negative_rate': fn/len(y_test)*100
        }

    # 6. VISUALIZAÇÕES
    print("\n=== Visualizações ===")

    # Matriz de confusão comparativa
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Threshold 0.5
    cm_default = confusion_matrix(y_test, (y_pred_proba >= 0.5).astype(int))
    disp1 = ConfusionMatrixDisplay(confusion_matrix=cm_default, 
                                  display_labels=['Não Queda', 'Queda'])
    disp1.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Threshold 0.5")
    
    # Threshold ótimo
    cm_optimal = confusion_matrix(y_test, (y_pred_proba >= optimal_thresh).astype(int))
    disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_optimal,
                                  display_labels=['Não Queda', 'Queda'])
    disp2.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Threshold Ótimo ({optimal_thresh:.2f})")

    plt.tight_layout()
    plt.savefig('resultados/MC.png')
    plt.show()

    # Curvas de desempenho
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Curva Precision-Recall
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    ax1.plot(recall, precision, marker='.', linewidth=2)
    ax1.set_xlabel("Recall", fontsize=12)
    ax1.set_ylabel("Precision", fontsize=12)
    ax1.set_title("Curva Precision-Recall", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0.95, color='red', linestyle='--', alpha=0.7, label='Recall 95%')
    ax1.legend()

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    ax2.plot(fpr, tpr, marker='.', linewidth=2, label=f'AUC = {test_auc:.3f}')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax2.set_xlabel("Taxa de Falsos Positivos", fontsize=12)
    ax2.set_ylabel("Taxa de Verdadeiros Positivos (Recall)", fontsize=12)
    ax2.set_title("Curva ROC", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('resultados/Curva_ROC_&_Precision_Recall.png')
    plt.show()

    # 7. RECOMENDAÇÃO FINAL DO THRESHOLD
    print("\n" + "="*60)
    print("RECOMENDAÇÃO FINAL")
    print("="*60)

    print("Para detecção de quedas, recomendo:")
    if optimal_thresh < 0.4:
        print("✅ Usar threshold BAIXO (~0.3-0.4) - Prioriza DETECÇÃO")
        print("   (Mais sensível, mas pode ter mais falsos positivos)")
    elif optimal_thresh > 0.6:
        print("✅ Usar threshold ALTO (>0.6) - Prioriza PRECISÃO")
        print("   (Menos falsos positivos, mas pode perder algumas quedas)")
    else:
        print("✅ Usar threshold BALANCEADO (~0.5)")
        print("   (Equilíbrio entre detecção e precisão)")

    print(f"\nThreshold sugerido: {optimal_thresh:.3f}")
    
    # --------------------
    # CROSS-VALIDATION VISUAL
    # --------------------
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    plt.figure(figsize=(8,6))
    plt.boxplot(cv_scores, vert=False)
    plt.title("Distribuição dos F1-Scores (10-Fold CV)")
    plt.xlabel("F1-Score")
    plt.savefig("resultados/crossval_boxplot.png")
    plt.close()

    # --------------------
    # LEARNING CURVES
    # --------------------
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10)
    )
    plt.figure(figsize=(10,6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), label="Treino")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), label="Validação")
    plt.fill_between(train_sizes, np.mean(test_scores, axis=1) - np.std(test_scores, axis=1),
                     np.mean(test_scores, axis=1) + np.std(test_scores, axis=1), alpha=0.2)
    plt.xlabel("Tamanho do conjunto de treino")
    plt.ylabel("F1-Score")
    plt.title("Curva de Aprendizado")
    plt.legend()
    plt.tight_layout()
    plt.savefig("resultados/learning_curve.png")
    plt.close()

    # --------------------
    # MÉTRICAS DERIVADAS
    # --------------------
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    fpr = fp / (fp + tn)

    print("\nMétricas adicionais:")
    print(f"Specificity: {specificity:.3f}")
    print(f"False Positive Rate: {fpr:.3f}")
    print(f"Sensitivity (Recall): {tp/(tp+fn):.3f}")
    print(f"Precision: {tp/(tp+fp):.3f}")

    # salva confusion matrix derivada
    fig, ax = plt.subplots(figsize=(6,5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Não Queda','Queda'])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Matriz de Confusão - Teste")
    plt.savefig("resultados/confusion_matrix_final.png")
    plt.close()

    print("\n✅ Todos os gráficos foram salvos na pasta 'resultados/'.")

    return optimal_thresh, evaluation_report

# Função auxiliar para uso rápido
def quick_evaluate(model, X_test, y_test, threshold=0.5):
    """Avaliação rápida do modelo"""
    y_pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    print(classification_report(y_test, y_pred, target_names=["Não Queda", "Queda"]))
    cm = confusion_matrix(y_test, y_pred)
    print(f"Matriz de Confusão:\n{cm}")
    return cm