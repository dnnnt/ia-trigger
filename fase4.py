import time
import dxcam
import cv2
import torch
from ultralytics import YOLO

def main():
    print("Carregando o modelo YOLOv8 otimizado...")
    
    # Caminho completo para os seus pesos treinados
    # O r antes das aspas indica uma "raw string", evitando erros com barras no Windows (\t, \a, etc.)
    model_path = r"C:\Users\joaqu\codigos\aimbot\aimbot\runs\detect\train-3\weights\best.pt"
    
    model = YOLO(model_path)
    model.to("cuda")
    
    # Prepara o modelo para meia precisão (FP16/Tensor Cores) diretamente na GPU
    model.model.half()

    camera = dxcam.create(output_color="BGR")
    
    screen_width, screen_height = 1920, 1080
    crop_w, crop_h = 320, 320
    left = (screen_width - crop_w) // 2
    top = (screen_height - crop_h) // 2
    region = (left, top, left + crop_w, top + crop_h)

    screen_center_x = crop_w // 2
    screen_center_y = crop_h // 2

    camera.start(region=region, target_fps=144)
    start_time = time.time()
    frame_count = 0

    try:
        with torch.no_grad():
            while True:
                frame = camera.get_latest_frame()
                if frame is None:
                    continue

                frame_count += 1

                # Predict limpo e sem o argumento 'half' depreciado
                results = model.predict(
                    source=frame, 
                    device=0, 
                    classes=[0], 
                    conf=0.15,
                    verbose=False
                )
                
                annotated_frame = frame.copy()
                cv2.circle(annotated_frame, (screen_center_x, screen_center_y), 3, (0, 255, 255), -1)

                min_distance = float('inf')
                target_offset = None
                target_center = None

                boxes = results[0].boxes
                if len(boxes) > 0:
                    coords = boxes.xyxy.cpu().numpy()
                    for box in coords:
                        x1, y1, x2, y2 = map(int, box[:4])
                        
                        target_x = (x1 + x2) // 2
                        target_y = (y1 + y2) // 2

                        delta_x = target_x - screen_center_x
                        delta_y = target_y - screen_center_y
                        distance = (delta_x**2 + delta_y**2) ** 0.5

                        if distance < min_distance:
                            min_distance = distance
                            target_offset = (delta_x, delta_y)
                            target_center = (target_x, target_y)

                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if target_center is not None and target_offset is not None:
                    dx, dy = target_offset
                    cv2.line(annotated_frame, (screen_center_x, screen_center_y), target_center, (0, 0, 255), 2)
                    cv2.putText(annotated_frame, f"Delta X: {dx} | Delta Y: {dy}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.imshow("Fase 3 Limpa - Alta Velocidade", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                elapsed = time.time() - start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    print(f"FPS Limpo: {fps:.2f} | Delta: {target_offset}")
                    frame_count = 0
                    start_time = time.time()

    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()