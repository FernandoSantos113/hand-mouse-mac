# MacBook Hand Mouse (Controle por Gestos)

Controle o cursor do seu MacBook usando apenas a mão na frente da câmera (FaceTime HD), com baixa latência via API nativa `Quartz` (`CoreGraphics`) do macOS e rastreamento de 21 pontos da mão via `MediaPipe`.

## Mapa de Gestos

| Gesto | Ação no macOS |
| :--- | :--- |
| **Indicador levantado** | Move o cursor suavemente pela tela |
| **Pinça (Polegar + Indicador)** | Clique esquerdo (se segurar a pinça fechada, **arrasta** janelas/arquivos) |
| **Dupla Pinça rápida (Polegar + Indicador)** | Duplo clique |
| **Pinça (Polegar + Dedo Médio)** | Clique com o botão direito |
| **2 Dedos levantados (Indicador + Médio)** | Rolagem (Scroll) vertical ao mover a mão para cima/baixo |
| **3 ou 4 Dedos levantados + afastar/aproximar Polegar e Indicador** | **Expandir / Contrair (Zoom In / Zoom Out)** (`Cmd +` / `Cmd -`) |
| **Mão fechada (Punho)** | Pausa o rastreamento (embreagem para descansar a mão) |

## Instalação e Execução

1. Crie e ative o ambiente virtual (usando o Python 3.9 nativo do macOS para compatibilidade com o `mediapipe` em Mac Intel):
   ```bash
   cd hand-mouse-mac
   /usr/bin/python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   ```

2. Execute o projeto:
   ```bash
   .venv/bin/python hand_mouse.py
   ```

3. **Permissões do macOS**:
   Na primeira execução, o macOS solicitará permissão de **Câmera** e de **Acessibilidade** (para o Terminal / IDE poder mover o cursor e clicar):
   - Vá em **Ajustes do Sistema > Privacidade e Segurança > Acessibilidade** e ative o seu Terminal / Antigravity.
   - Vá em **Ajustes do Sistema > Privacidade e Segurança > Câmera** e permita o acesso.
