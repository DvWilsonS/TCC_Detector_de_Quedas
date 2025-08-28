#include "FallDetectorLR.h"
#include <math.h>

// ===== SCALER MEAN =====
const float SCALER_MEAN[10] = {
    0.06600112f, 1.05983770f, 5.30550909f, 23.58337402f, 0.00734254f, 0.07521576f, 0.02872172f, 97.21598816f, 2.62745905f, -0.14898527f
};

// ===== SCALER SCALE =====
const float SCALER_SCALE[10] = {
    0.11324580f, 0.40744853f, 10.99374294f, 43.55912399f, 0.02937771f, 0.14800437f, 0.06925790f, 37.04650116f, 1.00125682f, 0.46041077f
};

// ===== PARÂMETROS =====
#define IMPACT_THRESHOLD 1.50f   // pico mínimo de aceleração (g)
#define MODEL_THRESHOLD 0.60f   // threshold do classificador

// ===== LOGISTIC REGRESSION MODEL =====
float rf_predict_proba(const float *features) {
    float normalized_features[NUM_FEATURES];
    for (int i = 0; i < NUM_FEATURES; i++) {
        normalized_features[i] = (features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];
    }

    float score = 1.60038417f;
    score -= normalized_features[0] * 10.16279030f;
    score -= normalized_features[1] * 24.18485641f;
    score -= normalized_features[2] * 2.75187206f;
    score -= normalized_features[3] * 11.34993458f;
    score -= normalized_features[4] * 6.34320354f;
    score += normalized_features[5] * 2.27553248f;
    score += normalized_features[6] * 2.46959138f;
    score += normalized_features[7] * 16.15619850f;
    score += normalized_features[8] * 16.15619850f;
    score += normalized_features[9] * 0.93158007f;

    if (score > 10.0f) return 0.9999f;
    if (score < -10.0f) return 0.0001f;
    return 1.0f / (1.0f + expf(-score));
}

// ===== PREDICT COM PRÉ-FILTRO =====
bool rf_predict(const float *features) {
    if (features[0] < IMPACT_THRESHOLD) {
        return false;
    }
    float prob = rf_predict_proba(features);
    return prob > MODEL_THRESHOLD;
}
