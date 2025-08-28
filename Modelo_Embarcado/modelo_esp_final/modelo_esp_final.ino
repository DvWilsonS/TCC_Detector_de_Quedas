#include <MPU9250_WE.h>
#include <Wire.h>
#include "FallDetectorLR.h"
#include <WiFi.h>
#include <PubSubClient.h>

#define MPU9250_ADDR 0x68
MPU9250_WE mpu(MPU9250_ADDR);

// ======= CONFIGURAÇÕES WIFI e MQTT =======
#define WIFI_SSID "brisa-2026088"
#define WIFI_PASSWORD "646g23hk"
#define MQTT_SERVER "broker.hivemq.com"  // Ou use IP do seu broker
#define MQTT_PORT 1883
#define MQTT_TOPIC_PUB "sensor/queda/dados"
#define MQTT_TOPIC_SUB "sensor/queda/comandos"

// ======= CONFIGURAÇÕES SENSOR =======
#define WINDOW_SIZE 75
#define SAMPLE_RATE 50
#define FILTER_ALPHA 0.2
#define DEBUG_FEATURES true   

// ======= VARIÁVEIS =======
float accelXBuffer[WINDOW_SIZE];
float accelYBuffer[WINDOW_SIZE]; 
float accelZBuffer[WINDOW_SIZE];
float accelMagBuffer[WINDOW_SIZE];
float gyroXBuffer[WINDOW_SIZE];
float gyroYBuffer[WINDOW_SIZE];
float gyroZBuffer[WINDOW_SIZE];
int bufferIndex = 0;
xyzFloat gyroBias = {0, 0, 0};
bool isGyroCalibrated = false;
float gyroMag[WINDOW_SIZE];
float pitchValues[WINDOW_SIZE];

// ======= Timer =======
unsigned long lastSampleTime = 0;

// ======= Objetos WiFi e MQTT =======
WiFiClient espClient;
PubSubClient mqttClient(espClient);

// ======= Funções Auxiliares =======
void testSensorReadings() {
    Serial.println("=== TESTE DE SENSORES ===");
    
    for(int i=0; i<10; i++) {
        xyzFloat accel = mpu.getGValues();
        xyzFloat gyro = mpu.getGyrValues();
        
        float accelMag = sqrt(accel.x*accel.x + accel.y*accel.y + accel.z*accel.z);
        float gyroMag = sqrt(gyro.x*gyro.x + gyro.y*gyro.y + gyro.z*gyro.z);
        
        Serial.print("Accel: ");
        Serial.print(accel.x, 2); Serial.print("g, ");
        Serial.print(accel.y, 2); Serial.print("g, ");
        Serial.print(accel.z, 2); Serial.print("g | Mag: ");
        Serial.print(accelMag, 2); Serial.println("g");
        
        Serial.print("Gyro: ");
        Serial.print(gyro.x, 2); Serial.print("°/s, ");
        Serial.print(gyro.y, 2); Serial.print("°/s, ");
        Serial.print(gyro.z, 2); Serial.print("°/s | Mag: ");
        Serial.print(gyroMag, 2); Serial.println("°/s");
        
        delay(1000);
    }
}

float meanVal(float *data, int len) {
    float sum = 0;
    for(int i=0; i<len; i++) sum += data[i];
    return sum / len;
}

float calculateStdDev(float *data, int len) {
    float mean_val = meanVal(data, len);
    float sum = 0;
    for(int i=0; i<len; i++) {
        sum += pow(data[i] - mean_val, 2);
    }
    float std_dev = sqrt(sum / len);
    
    return std_dev;
}

float maxVal(float *data, int len) {
    float maxv = data[0];
    for(int i=1; i<len; i++) if(data[i] > maxv) maxv = data[i];
    return maxv;
}

float minVal(float *data, int size) {
    float minV = data[0];
    for (int i = 1; i < size; i++) if (data[i] < minV) minV = data[i];
    return minV;
}

// Impact Score: pico relativo ao valor médio
float calculateImpactScore(float *data, int size) {
    float mean = meanVal(data, size);
    float maxV = maxVal(data, size);
    return maxV - mean;
}

float calculatePitch(float ax, float ay, float az) {
    return atan2(-ax, sqrt(ay*ay + az*az));
}

// Post Impact Var: variância nos últimos 30%
float calculatePostImpactVar(float *data, int size) {
    int start = size * 0.7;
    float mean = meanVal(data + start, size - start);
    float var = 0.0f;
    for (int i = start; i < size; i++) {
        float diff = data[i] - mean;
        var += diff * diff;
    }
    return var / (size - start);
}

// Immobility Score: std nos últimos 30%
float calculateImmobilityScore(float *data, int size) {
    int start = size * 0.7;
    return calculateStdDev(data + start, size - start);
}

float calculateFFTEnergy(float *data, int len) {
    float sumSquares = 0;
    for(int i=0; i<len; i++) {
        sumSquares += data[i] * data[i];
    }
    return sumSquares;
}

float calculateFFTMean(float *data, int len) {
    return meanVal(data, len);
}

void calibrateGyro() {
    Serial.println("Calibrando giroscópio... Mantenha imóvel!");
    delay(2000);
    
    float gx = 0, gy = 0, gz = 0;
    const int numSamples = 100;
    
    for(int i=0; i<numSamples; i++) {
        xyzFloat g = mpu.getGyrValues();
        gx += g.x; 
        gy += g.y; 
        gz += g.z;
        delay(10);
        
        if(i % 20 == 0) Serial.print(".");
    }
    
    gyroBias.x = gx / numSamples;
    gyroBias.y = gy / numSamples;
    gyroBias.z = gz / numSamples;
    isGyroCalibrated = true;
    
    Serial.println("\n✅ Calibração completa!");
    Serial.print("Bias X: "); Serial.print(gyroBias.x, 2); Serial.println("°/s");
    Serial.print("Bias Y: "); Serial.print(gyroBias.y, 2); Serial.println("°/s");
    Serial.print("Bias Z: "); Serial.print(gyroBias.z, 2); Serial.println("°/s");
}

void diagnoseGyro() {
    Serial.println("=== DIAGNÓSTICO DO GIROSCÓPIO ===");
    
    for(int i=0; i<20; i++) {
        xyzFloat gyro = mpu.getGyrValues();
        
        Serial.print("Raw Gyro: ");
        Serial.print(gyro.x, 2); Serial.print("°/s, ");
        Serial.print(gyro.y, 2); Serial.print("°/s, ");
        Serial.print(gyro.z, 2); Serial.println("°/s");
        
        // Verifique se há valores absurdos
        if(abs(gyro.x) > 100 || abs(gyro.y) > 100 || abs(gyro.z) > 100) {
            Serial.println("⚠️  VALOR ALARME!");
        }
        
        delay(100);
    }
}

// ======= Funções WiFi e MQTT =======
void setupWiFi() {
    Serial.println();
    Serial.print("Conectando à rede: ");
    Serial.println(WIFI_SSID);
    
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    
    Serial.println("");
    Serial.println("WiFi conectado!");
    Serial.print("Endereço IP: ");
    Serial.println(WiFi.localIP());
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
    // Processa mensagens recebidas
    Serial.print("Mensagem recebida [");
    Serial.print(topic);
    Serial.print("]: ");
    
    char message[length + 1];
    for (int i = 0; i < length; i++) {
        message[i] = (char)payload[i];
    }
    message[length] = '\0';
    
    Serial.println(message);
    
    // Comandos que podem ser recebidos
    if (strcmp(message, "CALIBRAR") == 0) {
        Serial.println("Comando de calibração recebido");
        calibrateGyro();
    } else if (strcmp(message, "TESTAR") == 0) {
        Serial.println("Comando de teste recebido");
        testSensorReadings();
    }
}

void reconnectMQTT() {
    while (!mqttClient.connected()) {
        Serial.print("Tentando conexão MQTT...");
        
        // Tenta conectar com um ID único
        String clientId = "ESP32-FallDetector-";
        clientId += String(random(0xffff), HEX);
        
        if (mqttClient.connect(clientId.c_str())) {
            Serial.println("conectado!");
            
            // Inscreve-se no tópico de comandos
            mqttClient.subscribe(MQTT_TOPIC_SUB);
            Serial.print("Inscrito no tópico: ");
            Serial.println(MQTT_TOPIC_SUB);
        } else {
            Serial.print("falha, rc=");
            Serial.print(mqttClient.state());
            Serial.println(" tentando novamente em 5 segundos");
            delay(5000);
        }
    }
}

void sendMQTTData(float decision, float* rawFeatures) {
    // Prepara mensagem JSON com os dados
    String payload = "{";
    payload += "\"queda\":"; 
    payload += decision ? "true" : "false";
    payload += ",\"features\":[";
    
    for(int i = 0; i < NUM_FEATURES; i++) {
        payload += String(rawFeatures[i], 6);
        if(i < NUM_FEATURES - 1) payload += ",";
    }
    
    payload += "],\"timestamp\":";
    payload += millis();
    payload += "}";
    
    // Publica a mensagem
    mqttClient.publish(MQTT_TOPIC_PUB, payload.c_str(), true);
    
    #if DEBUG_FEATURES
    Serial.print("Enviando via MQTT: ");
    Serial.println(payload);
    #endif
}

// ======= Setup =======
void setup() {
    Serial.begin(115200);
    Wire.begin();
    
    // Configura WiFi e MQTT
    setupWiFi();
    mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
    mqttClient.setCallback(mqttCallback);
    
    if(!mpu.init()) {
        Serial.println("MPU9250 não encontrado!");
        while(1);
    }
    
    Serial.println("Calibrando sensor...");
    mpu.autoOffsets();
    delay(2000);
    
    mpu.setAccRange(MPU9250_ACC_RANGE_4G);
    mpu.setGyrRange(MPU9250_GYRO_RANGE_500);
    Serial.println("Sistema pronto!");
}

// ======= Loop Principal =======
void loop() {
    // Mantém conexão MQTT ativa
    if (!mqttClient.connected()) {
        reconnectMQTT();
    }
    mqttClient.loop();
    
    unsigned long now = millis();
    if (now - lastSampleTime >= (1000 / SAMPLE_RATE)) {
        lastSampleTime = now;

        xyzFloat accel = mpu.getGValues();
        xyzFloat gyro = mpu.getGyrValues();
        if(isGyroCalibrated) {
            gyro.x -= gyroBias.x;
            gyro.y -= gyroBias.y;
            gyro.z -= gyroBias.z;
        }
        gyro.x = constrain(gyro.x, -500.0, 500.0);
        gyro.y = constrain(gyro.y, -500.0, 500.0);
        gyro.z = constrain(gyro.z, -500.0, 500.0);

        if(abs(gyro.x) > 500 || abs(gyro.y) > 500 || abs(gyro.z) > 500) {
            Serial.println("🚨 VALOR ABSURDO DE GIROSCÓPIO!");
            return;
        }

        // Armazena dados
        accelXBuffer[bufferIndex] = accel.x;
        accelYBuffer[bufferIndex] = accel.y;
        accelZBuffer[bufferIndex] = accel.z;
        gyroXBuffer[bufferIndex] = gyro.x;
        gyroYBuffer[bufferIndex] = gyro.y;
        gyroZBuffer[bufferIndex] = gyro.z;

        float accelMag = sqrt(accel.x*accel.x + accel.y*accel.y + accel.z*accel.z);
        accelMagBuffer[bufferIndex] = accelMag;

        bufferIndex++;

        if (bufferIndex >= WINDOW_SIZE) {
            bufferIndex = 0;
        
            // === MAGNITUDE GIRO ===
            for(int i=0; i<WINDOW_SIZE; i++) {
                gyroMag[i] = sqrt(gyroXBuffer[i]*gyroXBuffer[i] + 
                                  gyroYBuffer[i]*gyroYBuffer[i] + 
                                  gyroZBuffer[i]*gyroZBuffer[i]);
            }
        
            // === PITCH ===
            for(int i=0; i<WINDOW_SIZE; i++) {
                pitchValues[i] = calculatePitch(accelXBuffer[i], accelYBuffer[i], accelZBuffer[i]);
            }
        
            // === 10 FEATURES ===
            float rawFeatures[NUM_FEATURES];
            rawFeatures[0] = calculateStdDev(accelMagBuffer, WINDOW_SIZE);          // accel_mag_std_filt
            rawFeatures[1] = minVal(accelMagBuffer, WINDOW_SIZE);                   // accel_mag_min_filt
            rawFeatures[2] = calculateStdDev(gyroMag, WINDOW_SIZE);                 // gyro_std
            rawFeatures[3] = maxVal(gyroMag, WINDOW_SIZE);                          // gyro_max
            rawFeatures[4] = calculateImpactScore(accelMagBuffer, WINDOW_SIZE);     // impact_score
            rawFeatures[5] = calculateStdDev(pitchValues, WINDOW_SIZE);             // pitch_std
            rawFeatures[6] = calculatePostImpactVar(accelMagBuffer, WINDOW_SIZE);   // post_impact_var
            rawFeatures[7] = calculateImmobilityScore(accelMagBuffer, WINDOW_SIZE); // immobility_score
            rawFeatures[8] = calculateFFTEnergy(accelMagBuffer, WINDOW_SIZE);       // fft_energy
            rawFeatures[9] = calculateFFTMean(accelMagBuffer, WINDOW_SIZE);         // fft_mean
        
            // ======= DEBUG: imprima as features =======
            #if DEBUG_FEATURES
            Serial.println("=== FEATURES EXTRAÍDAS ===");
            for(int i=0; i<NUM_FEATURES; i++) {
                Serial.print("F"); Serial.print(i); Serial.print(": ");
                Serial.println(rawFeatures[i], 6);
            }
            Serial.println("----------------------------------");
            #endif
        
            // ======= CLASSIFICAÇÃO =======
            float decision = rf_predict(rawFeatures);
            
            Serial.print("Decision: ");
            if (decision) {
                Serial.println("🚨 QUEDA!");
            } else {
                Serial.println("Normal");
            }
            Serial.println("----------------------------------");
            
            // ======= ENVIA DADOS VIA MQTT =======
            sendMQTTData(decision, rawFeatures);
        }
    }
}
