# Configurações globais do projeto
import numpy as np

# Parâmetros de processamento
WINDOW_SIZE = 75
OVERLAP = 0.3
SAMPLE_RATE = 50
AUGMENTATION_FACTOR = 1

# Parâmetros do modelo
RANDOM_STATE = 42
TEST_SIZE = 0.3
CV_FOLDS = 5

# Paths
DATA_PATH = "dataset"
MODELS_PATH = "models"
ARDUINO_OUTPUT_PATH = "arduino_esp32_output"