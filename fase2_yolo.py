import time
import dxcam
import cv2
from ultralytics import YOLO

def main():
    # 1. Carrega o modelo leve YOLOv8 (ele baixará yolov8n.pt automaticamente no primeiro uso)
    print("Carregando o modelo YOLOv8...")
    model = YOLO("yolov8n.pt")
    
    # Envia o modelo para rodar nativamente na GPU NVIDIA (CUDA)
    model.to("cuda")

    # 2. Inicializa o DXCam
    camera = dxcam.create(output_color="BGR")
    
    # 3. Define a região central 320x320
    screen_width, screen_height = 1920, 1080
    crop_width, crop_height = 320, 320
    left = (screen_width - crop_width) // 2
    top = (screen_height - crop_height) // 2
    right = left + crop_width
    bottom = top + crop_height
    region = (left, top, right, bottom)

    print(f"Iniciando captura e detecção na região: {region}")
    camera.start(region=region, target_fps=144)

    start_time = time.time()
    frame_count = 0

    try:
        while True:
            frame = camera.get_latest_frame()
            
            if frame is not None:
                frame_count += 1

                # 4. Processa o frame com o YOLO na GPU
                # verbose=False desativa o texto excessivo no terminal
                results = model.predict(source=frame, device=0, verbose=False)
                
                # Renderiza as caixas delimitadoras (bounding boxes) no frame
                annotated_frame = results[0].plot()

                # 5. Exibe a janela com as detecções em tempo real
                cv2.imshow("Fase 2 - IA enxergando em Tempo Real", annotated_frame)

                # Pressione 'q' na janela do OpenCV para fechar
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                # Exibe o FPS total (Captura + Inferência da IA) no console
                elapsed_time = time.time() - start_time
                if elapsed_time >= 1.0:
                    fps = frame_count / elapsed_time
                    print(f"FPS da IA em Tempo Real: {fps:.2f}")
                    frame_count = 0
                    start_time = time.time()

    except KeyboardInterrupt:
        pass
    finally:
        print("\nEncerrando...")
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()