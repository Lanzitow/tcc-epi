# 🪖 Sistema de Detecção e Monitoramento de EPI na Construção Civil

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo%20ao%20Vivo-blue)](https://huggingface.co/spaces/AlanDemetrio/epi-detection-yolo26n)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLO26n](https://img.shields.io/badge/Model-YOLO26n-FF6F00?logo=ultralytics&logoColor=white)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Este repositório contém a demonstração interativa e o código-fonte da aplicação de **Visão Computacional para Monitoramento de Conformidade de EPIs** (Equipamentos de Proteção Individual) desenvolvida como Trabalho de Conclusão de Curso (TCC) na **Universidade de Sorocaba (UNISO)**.

---

## 🚀 Teste a Aplicação Online

Acesse a demonstração interativa rodando ao vivo no Hugging Face Spaces:

👉 **[Clique aqui para acessar o App no Hugging Face Spaces](https://huggingface.co/spaces/AlanDemetrio/epi-detection-yolo26n)**

---

## 🎯 Objetivos do Projeto

- **Detecção Multiclasse:** Identificação precisa de 3 classes principais de segurança em canteiros de obras:
  - ⛑️ **Helmet** (Capacete de segurança)
  - 🦺 **Vest** (Colete refletivo)
  - 🥾 **Shoes** (Calçado de segurança)
- **Módulo de Conformidade & Alarme:** Associação espacial entre pessoas e EPIs para detectar ausência de equipamentos obrigatórios.
- **Registro & Auditoria:** Geração automática de logs de infração (`.csv`) e salvamento de imagens de evidência.
- **Privacidade por Design (LGPD):** Aplicação de desfoque (blur) na região superior das caixas de detecção de pessoas para proteção de dados pessoais.

---

## 📊 Desempenho do Modelo

O modelo foi treinado com o algoritmo **YOLO26n** durante 50 épocas na GPU T4 via Google Colab, alcançando as seguintes métricas de validação:

| Métrica | Valor |
| :--- | :--- |
| **mAP@0,5 Global** | **0,877** (87,7%) |
| **F1-Score Máximo** | **0,84** (com threshold de confiança em 0.494) |
| **AP@0,5 - Capacete (helmet)** | 0,957 |
| **AP@0,5 - Colete (Vest)** | 0,894 |
| **AP@0,5 - Calçado (shoes)** | 0,780 |

---

## 🛠️ Tecnologias Utilizadas

- **Linguagem:** Python 3.11+
- **Detecção de Objetos:** Ultralytics YOLO (`YOLO26n` fine-tuned e `yolov8n` COCO para pessoas)
- **Interface Web:** Streamlit
- **Processamento de Imagem:** OpenCV & Pillow
- **Hospedagem:** Hugging Face Spaces

---

## 💻 Como Rodar Localmente

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/Lanzitow/tcc-epi.git](https://github.com/Lanzitow/tcc-epi.git)
   cd tcc-epi
