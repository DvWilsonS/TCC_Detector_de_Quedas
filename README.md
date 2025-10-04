# Detector de Quedas em Idosos – TCC

Projeto de Trabalho de Conclusão de Curso na área de sistemas embarcados, cujo objetivo é desenvolver um dispositivo vestível para detectar quedas em idosos usando ESP32, sensor IMU e técnicas de machine learning.

---

## 🧩 Estrutura do Repositório

| Pasta / Arquivo | Descrição |
|------------------|-----------|
| `arduino_esp32_output/` | Código de firmware para ESP32, scripts de envio / integração com hardware |
| `data_collect/` | Scripts e dados brutos de coleta com o sensor em diferentes cenários |
| `dataset/` | Dados organizados, rotulados e prontos para pré-processamento |
| `models/` | Modelos treinados (por exemplo, regressão logística) salvos para inferência |
| `resultados/` | Relatórios, métricas e gráficos comparativos de desempenho |
| `preprocess.py` | Pipeline de pré-processamento de dados (filtragem, normalização, segmentação) |
| `extract_feature.py` | Código de extração de características (features) a partir dos dados brutos |
| `model_training.py` | Script para treinar modelos, validar resultados cruzados etc. |
| `model_evaluation.py` | Avaliação dos modelos: cálculos de precisão, recall, F1, especificidade etc. |
| `export_arduino.py` | Conversão ou exportação dos parâmetros do modelo treinado para uso no firmware |
| `main.py` | Ponto de entrada para execução completa da pipeline (pré-processar → treinar → avaliar) |
| `config.py` | Arquivo de configuração global (parâmetros, caminhos, constantes) |

---

## 🚀 Instalação & Requisitos

Para rodar os scripts de treinamento e avaliação localmente:

### Pré-requisitos:

- Python 3.7+
- Bibliotecas (exemplo): `pandas`, `numpy`, `scikit-learn`, `matplotlib`
- Ambiente com permissões para leitura/escrita nos diretórios

### Instalação:

```bash
# Clonar o repositório
git clone https://github.com/DvWilsonS/TCC_Detector_de_Quedas.git
cd TCC_Detector_de_Quedas

# Instalar dependências (por exemplo usando pip)
pip install -r requirements.txt
