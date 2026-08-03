import os
import sys
import cv2  # Biblioteca OpenCV instalada no passo anterior
from roboflow_client import run_rumo_ao_champs_workflow, RoboflowInferenceError

# Configurações
INPUT_IMAGE = "0140.jpg"
OUTPUT_IMAGE = "0140_output.jpg"
# Usando o limiar de 45% para filtrar falsos positivos, igual ao teste anterior
CONFIDENCE_THRESHOLD = 0.45 

def draw_boxes_on_image(image_path, detections, output_path):
    """Carrega a imagem, desenha as caixas e salva o resultado."""
    
    # Carrega a imagem original
    image = cv2.imread(image_path)
    if image is None:
        print(f"Erro: Não foi possível carregar a imagem '{image_path}'.")
        return

    print(f"Desenhando {len(detections)} detecções na imagem...")

    for det in detections:
        # O Roboflow retorna o CENTRO (x, y) e LARGURA/ALTURA (w, h).
        # O OpenCV precisa dos cantos Superior Esquerdo (x1, y1) e Inferior Direito (x2, y2).
        
        # Converte as coordenadas
        x_centro = det['x']
        y_centro = det['y']
        largura = det['width']
        altura = det['height']

        x1 = int(x_centro - (largura / 2))
        y1 = int(y_centro - (altura / 2))
        x2 = int(x_centro + (largura / 2))
        y2 = int(y_centro + (altura / 2))

        # Define as cores baseadas na classe
        # OpenCV usa o formato BGR (Blue, Green, Red)
        cls_name = det['class'].lower()
        conf = det['confidence']

        if cls_name == 'head':
            color = (0, 255, 0) # Verde para Cabeça
            label = f"HEAD {conf}%"
        else: # classe 'enemy'
            color = (0, 0, 255) # Vermelho para Inimigo
            label = f"ENEMY {conf}%"

        # 1. Desenha a caixa de seleção (retângulo)
        # Espessura: 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # 2. Prepara e desenha o texto (label)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 1
        
        # Obtém o tamanho do texto para desenhar um fundo opaco atrás
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Desenha um retângulo preenchido para o fundo do texto
        cv2.rectangle(image, (x1, y1 - text_height - 5), (x1 + text_width, y1), color, -1)
        
        # Desenha o texto em branco por cima do fundo colorido
        cv2.putText(image, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    # Salva a imagem final no disco
    cv2.imwrite(output_path, image)
    print(f"Sucesso! Imagem salva como '{output_path}'.")

def parse_predictions(result, min_confidence):
    """Filtra o retorno bruto do Roboflow (reaproveitado do test_workflow.py)."""
    clean_detections = []
    
    for key, val in result.items():
        if isinstance(val, dict) and "predictions" in val:
            predictions = val["predictions"]
        elif isinstance(val, list):
            predictions = val
        else:
            continue
            
        for pred in predictions:
            if isinstance(pred, dict) and "class" in pred:
                confidence = pred.get("confidence", 0)
                if confidence >= min_confidence:
                    clean_detections.append({
                        "class": pred.get("class"),
                        "confidence": round(confidence * 100, 2),
                        "x": pred.get("x"),
                        "y": pred.get("y"),
                        "width": pred.get("width"),
                        "height": pred.get("height")
                    })
    return clean_detections

def main():
    if not os.environ.get("ROBOFLOW_API_KEY"):
        print("Erro: ROBOFLOW_API_KEY não definida.")
        sys.exit(1)

    if not os.path.exists(INPUT_IMAGE):
        print(f"Erro: A imagem '{INPUT_IMAGE}' não foi encontrada.")
        sys.exit(1)

    print(f"Processando '{INPUT_IMAGE}' via Roboflow API...")
    try:
        # Chame o workflow usando o client existente
        raw_result = run_rumo_ao_champs_workflow(
            image_input=INPUT_IMAGE,
            parameters={"confidence": CONFIDENCE_THRESHOLD}
        )
        
        # Filtra as detecções válidas
        detections = parse_predictions(raw_result, CONFIDENCE_THRESHOLD)

        if not detections:
            print("Nenhum objeto detectado acima do limiar de confiança. Nenhuma imagem será gerada.")
        else:
            # Desenha e salva
            draw_boxes_on_image(INPUT_IMAGE, detections, OUTPUT_IMAGE)

    except RoboflowInferenceError as e:
        print(f"\nErro no Workflow: {e}")
    except Exception as e:
        print(f"\nErro inesperado: {e}")

if __name__ == "__main__":
    main()