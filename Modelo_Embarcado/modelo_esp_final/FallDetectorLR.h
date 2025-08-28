#pragma once

#include <math.h>

extern const float SCALER_MEAN[10];
extern const float SCALER_SCALE[10];
float rf_predict_proba(const float *features);
bool rf_predict(const float *features);
const int NUM_FEATURES = 10;
