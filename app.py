import gradio as gr
from PIL import Image
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import spaces
import numpy as np

# Carrega os modelos
model_path = hf_hub_download(
    repo_id="AlanDemetrio/epi-detection-yolo26n",
    filename="best_final.pt"
)
model_epi = YOLO(model_path)
model_pessoa = YOLO("yolo26n.pt")

@spaces.GPU
def processar_imagem(image, conf_threshold):
    if image is None:
        return None, "Por favor, envie uma imagem."
        
    img_np = np.array(image)
    
    # Detecção de EPIs e Pessoas
    results_epi = model_epi.predict(source=image, conf=conf_threshold)[0]
    results_pessoa = model_pessoa.predict(source=image, classes=[0], conf=0.5)[0]
    
    # Plota a imagem com as detecções
    res_plotted = results_epi.plot()
    res_pil = Image.fromarray(res_plotted[:, :, ::-1])
    
    # Validação do status
    qtd_pessoas = len(results_pessoa.boxes)
    qtd_epis = len(results_epi.boxes)
    
    if qtd_pessoas > 0 and qtd_epis == 0:
        status_texto = f"⚠️ ALERTA: {qtd_pessoas} pessoa(s) detectada(s) SEM EPI registrado!"
    elif qtd_pessoas > 0 and qtd_epis > 0:
        status_texto = f"✅ OK: {qtd_pessoas} pessoa(s) detectada(s) com {qtd_epis} EPI(s) identificado(s)."
    elif qtd_epis > 0:
        status_texto = f"ℹ️ {qtd_epis} EPI(s) detectado(s) na imagem."
    else:
        status_texto = "Nenhuma pessoa ou EPI detectado."
        
    return res_pil, status_texto

# Texto explicativo formatado em Markdown
descricao_painel = """
### 🛠️ Como funciona este painel?
Envie uma imagem de canteiro de obras ou ambiente industrial para verificar a conformidade no uso de EPIs.
---
### 💡 O que é a **Confiança Mínima**?
A **Confiança Mínima** é o valor de certeza (de 0% a 100%) que o algoritmo de inteligência artificial precisa ter sobre um objeto para exibi-lo na tela como detectado.
* **Valores Baixos (ex: 0.10 a 0.25):** O modelo fica mais "sensível". Ele tenta capturar qualquer detalhe, mas pode gerar **falsos positivos** (como confundir alças de macacões ou sombras com coletes refletivos).
* **Valores Recomendados (0.40 a 0.50):** É o ponto de equilíbrio ideal. O modelo ignora ruídos visuais e falsos alarmes, mantendo apenas detecções com alto grau de certeza.
* **Valores Altos (ex: 0.70 a 0.90):** O modelo fica muito exigente. Ele só aceitará EPIs perfeitamente visíveis e com iluminação ideal, podendo ignorar equipamentos reais se estiverem parcialmente cobertos ou distantes.
"""

demo = gr.Interface(
    fn=processar_imagem,
    inputs=[
        gr.Image(type="pil", label="Imagem de Entrada"),
        gr.Slider(
            minimum=0.1, 
            maximum=1.0, 
            value=0.40, 
            step=0.05, 
            label="Confiança Mínima",
            info="Ajuste a exigência do modelo. Recomendado: 0.40 a 0.50 para evitar falsos alarmes."
        )
    ],
    outputs=[
        gr.Image(type="pil", label="Resultado da Detecção"),
        gr.Textbox(label="Status da Verificação")
    ],
    title="👷 Sistema de Detecção de EPIs",
    description=descricao_painel
)

if __name__ == "__main__":
    demo.launch()
