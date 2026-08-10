# 👁️ AI Vision Aim Assist & Triggerbot

Um sistema avançado de assistência de mira e triggerbot baseado em Inteligência Artificial e Visão Computacional (Computer Vision). Diferente dos cheats tradicionais que leem a memória do jogo (o que é facilmente detectável), este projeto analisa a tela em tempo real como um olho humano, utilizando modelos de detecção de objetos para identificar os alvos e realizar o rastreamento (tracking).

## 🚀 Funcionalidades Principais

*   🧠 **Detecção Neural:** Utiliza modelos de IA (ex: YOLOv8) otimizados para TensorRT/CUDA para detectar modelos de jogadores em tempo real com alta taxa de quadros (FPS).
*   🎯 **Auto-Aim (Aim Assist):** Puxada de mira automatizada em direção ao centro de massa ou cabeça do alvo detectado.
*   ⚡ **Triggerbot Inteligente:** Dispara automaticamente a arma assim que o modelo do inimigo entra no raio de ação da mira (crosshair).
*   📐 **FOV Customizável:** Definição de uma área (Field of View) na tela; a IA só processa e interage com alvos que entrarem dentro desse quadrado/círculo.
*   🤖 **Humanização e Suavidade (Smooth):** Algoritmos de interpolação e curvas de Bezier para simular movimentos humanos do mouse, evitando banimentos por comportamentos robóticos.
*   🛡️ **Segurança (Ring 3 / External):** O sistema não lê nem escreve na memória do jogo, operando de forma 100% externa através da captura de tela (Screen Grabber).

## 🛠️ Tecnologias Utilizadas

*   **Python 3.x**
*   **OpenCV:** Para processamento de imagem e renderização da área de captura.
*   **PyTorch / Ultralytics:** Para treinamento e execução do modelo de detecção de objetos (YOLO).
*   **DXcam / MSS:** Para captura de tela em altíssima velocidade.
*   **Win32api / Ctypes:** Para injeção de inputs de mouse a nível de sistema (hardware-like mouse movements).

## ⚙️ Requisitos de Sistema

*   **Placa de Vídeo (GPU):** Nvidia RTX série 20xx ou superior recomendada (Necessário suporte a CUDA).
*   **Drivers:** NVIDIA CUDA Toolkit e cuDNN instalados.
*   **Python:** Versão 3.10 ou superior.
