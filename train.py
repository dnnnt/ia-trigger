from ultralytics import YOLO

def main():
    # Carrega o modelo base do YOLOv8 (nano para maior velocidade de inferência)
    model = YOLO("yolov8n.pt")

    # Inicia o treinamento usando o seu dataset exportado do Roboflow
    model.train(
        data="dataset/data.yaml", # Caminho para o arquivo data.yaml dentro da pasta descompactada
        epochs=100,               # Número de rodadas de treino (pode parar antes se estagnar)
        imgsz=640,                # Resolução padrão das imagens
        batch=16,                 # Tamanho do lote de processamento
        device=0,                 # Usa a GPU dedicada (NVIDIA). Se der erro, mude para 'cpu'
        workers=2                 # Processamento paralelo de imagens
    )

if __name__ == "__main__":
    main()