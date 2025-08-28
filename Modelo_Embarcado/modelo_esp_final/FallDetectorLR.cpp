#include "FallDetectorLR.h"
#include <math.h>

// ===== SCALER MEAN =====
const float SCALER_MEAN[10] = {
    0.06599118f, 1.05996001f, 5.30555105f, 23.58341408f, 0.00732990f, 0.07521310f, 0.00410845f, 0.02874411f, 97.21292114f, 2.62737632f
};

// ===== SCALER SCALE =====
const float SCALER_SCALE[10] = {
    0.11323477f, 0.40713140f, 10.99372959f, 43.55911636f, 0.02930996f, 0.14798769f, 0.02588147f, 0.06920766f, 37.04838181f, 1.00130761f
};

// ===== PARÂMETROS =====
#define IMPACT_THRESHOLD 1.2f   // Mínimo pico de aceleração (em g) para validar queda
#define MODEL_THRESHOLD 0.2f   // Threshold do classificador (ajustado conforme ROC)

// ===== LOGISTIC REGRESSION MODEL =====
float rf_predict_proba(const float *features) {
    // Normalização das features
    float normalized_features[NUM_FEATURES];
    for (int i = 0; i < NUM_FEATURES; i++) {
        normalized_features[i] = (features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];
    }

    // Cálculo do score linear
    float score = 1.76366530f;
    score += normalized_features[0] * 12.96014118f;
    score += normalized_features[1] * 27.23585701f;
    score += normalized_features[2] * 1.51987672f;
    score += normalized_features[3] * 14.12380695f;
    score += normalized_features[4] * 5.51232624f;
    score += normalized_features[5] * 2.60867262f;
    score += normalized_features[6] * 2.83949494f;
    score += normalized_features[7] * 4.60837364f;
    score += normalized_features[8] * 18.00363159f;
    score += normalized_features[9] * 18.00363159f;

    // Proteção contra overflow na sigmoid
    if (score > 10.0f) return 0.9999f;
    if (score < -10.0f) return 0.0001f;

    // Aplica sigmoid
    return (1.0f / (1.0f + expf(-score)));
}

// ===== PREDICT COM PRÉ-FILTRO =====
bool rf_predict(const float *features) {
    if (features[0] < IMPACT_THRESHOLD) {
        return false;
    }
    float prob = rf_predict_proba(features);
    return prob > MODEL_THRESHOLD;
}
