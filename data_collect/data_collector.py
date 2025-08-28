import re
import serial
import csv
import os
import time
import keyboard
import pandas as pd
import numpy as np

SENSOR_LIMITS = {
    'accel': (-16, 16),  # ±16g
    'gyro': (-20, 20)    # ±20 rad/s
}

class DataCollector:
    def __init__(self, port='COM3', baudrate=115200):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.base_dir = "dataset"
        self.current_file = None
        self.current_writer = None
        self.current_category = None
        self.current_activity = None
        self.file_counter = {
            'normal': {'walking': 0, 'sitting': 0, 'standing': 0},
            'fall': {'forward': 0, 'backward': 0, 'lateral': 0},
            'transitions': {'jump': 0, 'quick_stand': 0, 'shake': 0},
            'idle': {'horizontal': 0, 'vertical': 0, 'hip': 0}
        }
        self.scan_existing_files()
        
    def scan_existing_files(self):
        """Verifica arquivos existentes e atualiza os contadores"""
        for category in self.file_counter.keys():
            category_path = os.path.join(self.base_dir, category)
            if not os.path.exists(category_path):
                continue
                
            for activity in self.file_counter[category].keys():
                pattern = re.compile(rf"^{activity}_(\d+)\.csv$")
                max_num = 0
                
                for filename in os.listdir(category_path):
                    match = pattern.match(filename)
                    if match:
                        file_num = int(match.group(1))
                        if file_num > max_num:
                            max_num = file_num
                
                self.file_counter[category][activity] = max_num
                
        print("Arquivos existentes detectados:")
        self.show_sample_summary()
        
    def connect(self):
        """Estabelece conexão serial"""
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            print(f"Conectado a {self.port}")
            self.wait_for_ready()
            return True
        except serial.SerialException as e:
            print(f"Erro ao conectar: {e}")
            return False
    
    def wait_for_ready(self):
        """Aguarda o sinal de pronto da ESP32"""
        print("Aguardando sinal READY...")
        while True:
            line = self.ser.readline().decode('utf-8').strip()
            if line == "READY":
                print("Dispositivo pronto!")
                break
            elif line:
                print(f"Dispositivo diz: {line}")
    
    def setup_folders(self):
        """Cria a estrutura de diretórios"""
        categories = ['normal', 'fall', 'transitions', 'idle']
        for category in categories:
            os.makedirs(os.path.join(self.base_dir, category), exist_ok=True)
    
    def validate_current_file(self):
        """Valida o arquivo atual após o encerramento da coleta"""
        if not self.current_file:
            print("Nenhum arquivo ativo para validar")
            return False
        
        filepath = self.current_file.name
        self.current_file.close()
        print(f"\n=== Validando arquivo: {filepath} ===")
        
        try:
            # Lê o arquivo CSV
            df = pd.read_csv(filepath)
            
            # Verifica se tem dados suficientes
            if len(df) < 10:
                print("⚠️ AVISO: Poucos dados coletados (menos de 10 amostras)")
                return False
            
            # Verifica limites físicos
            accel_cols = ['accel_x', 'accel_y', 'accel_z']
            gyro_cols = ['gyro_x', 'gyro_y', 'gyro_z']
            
            accel_valid = ((df[accel_cols] >= SENSOR_LIMITS['accel'][0]) & 
                          (df[accel_cols] <= SENSOR_LIMITS['accel'][1])).all().all()
            gyro_valid = ((df[gyro_cols] >= SENSOR_LIMITS['gyro'][0]) & 
                         (df[gyro_cols] <= SENSOR_LIMITS['gyro'][1])).all().all()
            
            if not accel_valid:
                print("⚠️ AVISO: Valores de acelerômetro fora dos limites físicos (±16g)")
            if not gyro_valid:
                print("⚠️ AVISO: Valores de giroscópio fora dos limites físicos (±20 rad/s)")
            
            # Calcula estatísticas básicas
            print("\nEstatísticas dos sensores:")
            print("Acelerômetro [g]:")
            print(df[accel_cols].describe().loc[['mean', 'std', 'min', 'max']])
            print("\nGiroscópio [rad/s]:")
            print(df[gyro_cols].describe().loc[['mean', 'std', 'min', 'max']])
            
            # Análise específica para quedas
            if self.current_category == 'fall':
                accel_mag = np.sqrt(df[accel_cols[0]]**2 + df[accel_cols[1]]**2 + df[accel_cols[2]]**2)
                impact = accel_mag.max()
                
                print("\nAnálise de queda:")
                print(f"Pico de aceleração: {impact:.2f}g")
                
                if impact < 1.5:
                    print("⚠️ AVISO: Pico de aceleração muito baixo para queda típica")
                elif impact > 10:
                    print("⚠️ AVISO: Pico de aceleração muito alto (possível erro)")
                else:
                    print("✅ Pico de aceleração dentro da faixa esperada para quedas")
            
            return accel_valid and gyro_valid
            
        except Exception as e:
            print(f"Erro ao validar arquivo: {str(e)}")
            return False
    
    def start_new_file(self, category, activity):
        time.sleep(0.5)
        """Inicia um novo arquivo CSV verificando existências anteriores"""
        # Valida o arquivo anterior se existir
        if self.current_file:
            self.validate_current_file()
            self.current_file = None
            self.current_writer = None
        
        # Incrementa o contador
        self.file_counter[category][activity] += 1
        count = self.file_counter[category][activity]
        filename = f"{activity}_{count}.csv"
        filepath = os.path.join(self.base_dir, category, filename)
        
        # Verifica se o arquivo já existe
        while os.path.exists(filepath):
            print(f"AVISO: {filename} já existe, incrementando número...")
            self.file_counter[category][activity] += 1
            count = self.file_counter[category][activity]
            filename = f"{activity}_{count}.csv"
            filepath = os.path.join(self.base_dir, category, filename)
        
        # Cria o novo arquivo
        self.current_file = open(filepath, 'w', newline='')
        self.current_writer = csv.writer(self.current_file)
        self.current_writer.writerow(['timestamp', 'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z'])
        
        self.current_category = category
        self.current_activity = activity
        
        print(f"\n▶ Iniciando: {category}/{activity} (Amostra #{count})")
        print("  Solte as teclas para começar o movimento...")
        
        while keyboard.is_pressed('1') or keyboard.is_pressed(activity[0]):
            time.sleep(0.1)
            
        print("  ✔ MOVIMENTO EM ANDAMENTO (5-10 segundos)...")

    def show_sample_summary(self):
        """Exibe um resumo das amostras coletadas"""
        print("\n=== RESUMO DE AMOSTRAS ===")
        for category, activities in self.file_counter.items():
            print(f"\n{category.upper()}:")
            for activity, count in activities.items():
                if count > 0:
                    print(f"  {activity}: {count} amostra(s)")
        print("========================")
    
    def process_data(self):
        """Processa os dados recebidos e grava no arquivo apropriado"""
        last_summary_time = time.time()
        try:
            while True:
                if self.ser.in_waiting:
                    line = self.ser.readline().decode('utf-8').strip()
                    if line.startswith('CALIBRATION'):
                        print(line)
                    elif line and self.current_writer:
                        data = line.split(',')
                        if len(data) == 7:
                            self.current_writer.writerow(data)
                
                # Mostra resumo a cada 30 segundos
                if time.time() - last_summary_time > 30:
                    self.show_sample_summary()
                    last_summary_time = time.time()
                
                # Verifica teclas de atalho
                if keyboard.is_pressed('1'):  # Atividades normais
                    if keyboard.is_pressed('w'):
                        self.start_new_file('normal', 'walking')
                    elif keyboard.is_pressed('s'):
                        self.start_new_file('normal', 'sitting')
                    elif keyboard.is_pressed('t'):
                        self.start_new_file('normal', 'standing')
                
                elif keyboard.is_pressed('2'):  # Quedas
                    if keyboard.is_pressed('f'):
                        self.start_new_file('fall', 'forward')
                    elif keyboard.is_pressed('b'):
                        self.start_new_file('fall', 'backward')
                    elif keyboard.is_pressed('l'):
                        self.start_new_file('fall', 'lateral')
                
                elif keyboard.is_pressed('3'):  # Transições
                    if keyboard.is_pressed('j'):
                        self.start_new_file('transitions', 'jump')
                    elif keyboard.is_pressed('q'):
                        self.start_new_file('transitions', 'quick_stand')
                    elif keyboard.is_pressed('s'):
                        self.start_new_file('transitions', 'shake')

                elif keyboard.is_pressed('4'):  # Repouso
                    if keyboard.is_pressed('h'):
                        self.start_new_file('idle', 'horizontal')
                    elif keyboard.is_pressed('v'):
                        self.start_new_file('idle', 'vertical')
                    elif keyboard.is_pressed('u'):
                        self.start_new_file('idle', 'hip')
                
                elif keyboard.is_pressed('v'):  # Validação manual
                    print("\nSolicitando validação do arquivo atual...")
                    if self.current_file:
                        self.validate_current_file()
                        self.current_file = None
                        self.current_writer = None
                    else:
                        print("Nenhum arquivo ativo para validar")
                    # Espera soltar a tecla
                    while keyboard.is_pressed('v'):
                        time.sleep(0.1)
                
                elif keyboard.is_pressed('0'):  # Encerrar
                    print("Encerrando coleta...")
                    if self.current_file:
                        self.validate_current_file()
                    break
                
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            print("\nColeta interrompida pelo usuário")
            if self.current_file:
                self.validate_current_file()
        finally:
            if self.current_file:
                self.current_file.close()
            if self.ser:
                self.ser.close()
            self.show_sample_summary()
            print("Coleta finalizada.")

def print_instructions():
    print("\n=== Instruções de Coleta ===")
    print("Atividades Normais (Pressione 1 +):")
    print("  w - Caminhada")
    print("  s - Sentar")
    print("  t - Ficar em pé")
    
    print("\nQuedas (Pressione 2 +):")
    print("  f - Queda frontal")
    print("  b - Queda para trás")
    print("  l - Queda lateral")
    
    print("\nTransições (Pressione 3 +):")
    print("  j - Pular")
    print("  q - Levantar rápido")
    print("  s - Levantar rápido")
    
    print("\nRepouso (Pressione 4 +):")
    print("  h - horizontal")
    print("  v - vertical")
    print("  t - quadril(caso clínico)")

    print("\nOutros Comandos:")
    print("  v - Validar arquivo atual")
    print("  0 - Encerrar coleta")
    print("===========================\n")

def main():
    print_instructions()
    
    collector = DataCollector(port='COM3')  # Altere para sua porta
    collector.setup_folders()
    
    if collector.connect():
        collector.process_data()

if __name__ == "__main__":
    main()