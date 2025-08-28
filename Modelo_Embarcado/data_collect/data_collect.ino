#include <MPU9250_WE.h>
#include <Wire.h>
#define MPU9250_ADDR 0x68

MPU9250_WE mpu(MPU9250_ADDR);

// Configurações de amostragem
const int SAMPLE_RATE = 50; // 50Hz
const int SAMPLE_DELAY_MS = 1000 / SAMPLE_RATE;

// Filtro média móvel
#define MOVING_AVG_SIZE 5

float accel_x_buf[MOVING_AVG_SIZE] = {0};
float accel_y_buf[MOVING_AVG_SIZE] = {0};
float accel_z_buf[MOVING_AVG_SIZE] = {0};

float gyro_x_buf[MOVING_AVG_SIZE] = {0};
float gyro_y_buf[MOVING_AVG_SIZE] = {0};
float gyro_z_buf[MOVING_AVG_SIZE] = {0};

int buf_index = 0;


// Função que atualiza o buffer e retorna média
void updateMovingAverage(xyzFloat newAccel, xyzFloat newGyro, xyzFloat &accelAvg, xyzFloat &gyroAvg) {
  accel_x_buf[buf_index] = newAccel.x;
  accel_y_buf[buf_index] = newAccel.y;
  accel_z_buf[buf_index] = newAccel.z;

  gyro_x_buf[buf_index] = newGyro.x;
  gyro_y_buf[buf_index] = newGyro.y;
  gyro_z_buf[buf_index] = newGyro.z;

  buf_index = (buf_index + 1) % MOVING_AVG_SIZE;

  accelAvg.x = accelAvg.y = accelAvg.z = 0;
  gyroAvg.x = gyroAvg.y = gyroAvg.z = 0;

  for(int i = 0; i < MOVING_AVG_SIZE; i++) {
    accelAvg.x += accel_x_buf[i];
    accelAvg.y += accel_y_buf[i];
    accelAvg.z += accel_z_buf[i];

    gyroAvg.x += gyro_x_buf[i];
    gyroAvg.y += gyro_y_buf[i];
    gyroAvg.z += gyro_z_buf[i];
  }

  accelAvg.x /= MOVING_AVG_SIZE;
  accelAvg.y /= MOVING_AVG_SIZE;
  accelAvg.z /= MOVING_AVG_SIZE;

  gyroAvg.x /= MOVING_AVG_SIZE;
  gyroAvg.y /= MOVING_AVG_SIZE;
  gyroAvg.z /= MOVING_AVG_SIZE;
}

void setup() {
  Serial.begin(115200);
  while(!Serial); // Aguarda conexão serial no USB

  Wire.begin();
  delay(3000); 
  if(!mpu.init()) {
    Serial.println("MPU9250 não encontrado!");
    while(1);
  }

  // Configuração do sensor
  mpu.setAccRange(MPU9250_ACC_RANGE_4G);
  mpu.setGyrRange(MPU9250_GYRO_RANGE_500);
  mpu.setSampleRateDivider(5);
  mpu.setAccDLPF(MPU9250_DLPF_6);
  mpu.setGyrDLPF(MPU9250_DLPF_6);

  calibrateSensor();

  Serial.println("READY"); // Sinaliza que está pronto
}

void calibrateSensor() {
  Serial.println("CALIBRATING... Mantenha o sensor imóvel!");
  delay(1000);
  mpu.autoOffsets();
  Serial.println("CALIBRATION_DONE");
}

void loop() {
  static unsigned long lastSampleTime = 0;
  unsigned long currentTime = millis();

  if(currentTime - lastSampleTime >= SAMPLE_DELAY_MS) {
    lastSampleTime = currentTime;

    xyzFloat accelRaw = mpu.getGValues();
    xyzFloat gyroRaw = mpu.getGyrValues();

    xyzFloat accelAvg, gyroAvg;
    updateMovingAverage(accelRaw, gyroRaw, accelAvg, gyroAvg);

    // Envia os valores filtrados
    Serial.print(currentTime); Serial.print(",");
    Serial.print(accelAvg.x, 4); Serial.print(",");
    Serial.print(accelAvg.y, 4); Serial.print(",");
    Serial.print(accelAvg.z, 4); Serial.print(",");
    Serial.print(gyroAvg.x, 2); Serial.print(",");
    Serial.print(gyroAvg.y, 2); Serial.print(",");
    Serial.println(gyroAvg.z, 2);
  }

  // Processa comandos recebidos
  if(Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if(cmd == "RECALIBRATE") {
      calibrateSensor();
    }
  }
}
