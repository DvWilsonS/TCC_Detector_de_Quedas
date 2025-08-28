#include <MPU9250_WE.h>
#include <Wire.h>
#define MPU9250_ADDR 0x68  // Use 0x69 se necessário

MPU9250_WE mpu(MPU9250_ADDR);

// ==============================================
// FUNÇÃO DE CALIBRAÇÃO AVANÇADA
// ==============================================
void calibrateMPU9250() {
  // CALIBRAÇÃO AUTOMÁTICA
  Serial.println("Iniciando calibração automática... Mantenha o sensor IMÓVEL!");
  delay(3000);
  mpu.autoOffsets();
  Serial.println("Calibração automática concluída!"); 
}

// ==============================================
// SETUP PRINCIPAL
// ==============================================
void setup() {
  Serial.begin(115200);
  Wire.begin();
  delay(5000);
  if (!mpu.init()) {
    Serial.println("MPU9250 não encontrado! Verifique:");
    Serial.println("- Conexões I2C (SDA/SCL)");
    Serial.println("- Endereço (0x68 ou 0x69)");
    Serial.println("- Alimentação 3.3V");
    while (1);
  }

  calibrateMPU9250(); // Chama a rotina de calibração
  Serial.println("\n=== MPU9250 PRONTO ===");
}

// ==============================================
// LOOP PRINCIPAL
// ==============================================
void loop() {
  // Leitura dos sensores
  xyzFloat accel = mpu.getGValues();     // Em g (9.81 m/s²)
  xyzFloat gyro = mpu.getGyrValues();    // Em graus/segundo
  xyzFloat mag = mpu.getMagValues();     // Em microteslas (μT)

  // Exibição formatada
  Serial.println("\n----------------------------------");
  Serial.println("ACELERÔMETRO (g)");
  Serial.print("X: "); Serial.print(accel.x, 4);
  Serial.print("  Y: "); Serial.print(accel.y, 4);
  Serial.print("  Z: "); Serial.println(accel.z, 4);

  Serial.println("GIROSCÓPIO (°/s)");
  Serial.print("X: "); Serial.print(gyro.x, 2);
  Serial.print("  Y: "); Serial.print(gyro.y, 2);
  Serial.print("  Z: "); Serial.println(gyro.z, 2);

  Serial.println("MAGNETÔMETRO (μT)");
  Serial.print("X: "); Serial.print(mag.x, 1);
  Serial.print("  Y: "); Serial.print(mag.y, 1);
  Serial.print("  Z: "); Serial.println(mag.z, 1);

  // Verificação de calibração (Z ~1g em repouso)
  Serial.print("Verificação: ");
  if (abs(accel.z - 1.0) < 0.05) {
    Serial.println("OK! Sensor calibrado.");
  } else {
    Serial.println("Atenção! Refazer calibração.");
  }

  delay(1000); // Intervalo entre leituras
}
