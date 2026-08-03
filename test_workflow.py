import os
import sys
from roboflow_client import run_rumo_ao_champs_workflow, RoboflowInferenceError

TEST_IMAGE_PATH = "0140.jpg"
CONFIDENCE_THRESHOLD = 0.45  # Considera apenas detecções com 45% ou mais de certeza

def parse_predictions(result, min_confidence=CONFIDENCE_THRESHOLD):
    """Filtra o retorno do Roboflow para extrair apenas detecções confiáveis."""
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
                
                # Ignora falsos positivos / detecções com baixa confiança
                if confidence >= min_confidence:
                    clean_detections.append({
                        "class": pred.get("class"),
                        "confidence": round(confidence * 100, 2),
                        "x": pred.get("x"),
                        "y": pred.get("y"),
                        "width": pred.get("width"),
                        "height": pred.get("height")
                    })
                    
    # Ordena as detecções da maior para a menor confiança
    clean_detections.sort(key=lambda item: item["confidence"], reverse=True)
    return clean_detections

def main():
    if not os.environ.get("ROBOFLOW_API_KEY"):
        print("Erro: ROBOFLOW_API_KEY não definida.")
        sys.exit(1)

    print(f"Testando a detecção na imagem '{TEST_IMAGE_PATH}' (Filtro: {int(CONFIDENCE_THRESHOLD*100)}%+)...")
    try:
        # Passa parâmetros adicionais caso o workflow aceite no Roboflow
        raw_result = run_rumo_ao_champs_workflow(
            image_input=TEST_IMAGE_PATH,
            parameters={"confidence": CONFIDENCE_THRESHOLD}
        )
        detections = parse_predictions(raw_result, min_confidence=CONFIDENCE_THRESHOLD)

        print("\n--- DETECÇÕES REAIS ---")
        if not detections:
            print("Nenhum inimigo ou cabeça detectado acima do limiar de confiança.")
        else:
            for i, det in enumerate(detections, 1):
                print(f"[{i}] Classe: {det['class']} | Confiança: {det['confidence']}% | Posição (X, Y): ({det['x']}, {det['y']})")

    except RoboflowInferenceError as e:
        print(f"\nErro no Workflow: {e}")

if __name__ == "__main__":
    main()