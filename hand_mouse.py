import math
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import Quartz

# ==============================================================================
# Configurações de Performance e Ergonomia
# ==============================================================================
CAM_W, CAM_H = 640, 360          # Resolução leve para câmera (garante alto FPS)
PROC_W, PROC_H = 320, 180        # Resolução reduzida para IA (3x mais rápido na CPU)

# Área útil na imagem onde a mão se move (confortável, sem levantar muito o braço)
BOX_X_MIN, BOX_X_MAX = 0.22, 0.78
BOX_Y_MIN, BOX_Y_MAX = 0.25, 0.82

# Histérese da Pinça (distância normalizada pelo tamanho da palma)
PINCH_START = 0.34               # Distância para fechar a pinça (clicar)
PINCH_RELEASE = 0.46             # Distância para soltar a pinça (evita clique falhando)
DRAG_HOLD_TIME = 0.18            # Segundos segurando a pinça para iniciar arraste
RIGHT_CLICK_COOLDOWN = 0.45      # Tempo mínimo entre cliques direitos
ZOOM_COOLDOWN = 0.22             # Intervalo entre passos de expandir/contrair


class OneEuroFilter:
    """
    Filtro 1-Euro: elimina tremedeira quando a mão está parada/lenta (precisão para clicar)
    e zera o atraso quando a mão se move rápido pela tela.
    """

    def __init__(self, min_cutoff=0.8, beta=12.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, t: float) -> float:
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None


class ThreadedCamera:
    """Captura frames em thread dedicada para nunca travar o loop do mouse."""

    def __init__(self, src=0, width=CAM_W, height=CAM_H):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=0.5)
        self.cap.release()


class MacMouseController:
    """Controlador nativo do mouse e teclado para macOS via Quartz (CoreGraphics)."""

    def __init__(self):
        main_display = Quartz.CGMainDisplayID()
        self.screen_w = Quartz.CGDisplayPixelsWide(main_display)
        self.screen_h = Quartz.CGDisplayPixelsHigh(main_display)
        self.curr_x = self.screen_w / 2.0
        self.curr_y = self.screen_h / 2.0
        self.is_dragging = False

    def move_to(self, x: float, y: float):
        self.curr_x = max(0.0, min(float(self.screen_w - 1), x))
        self.curr_y = max(0.0, min(float(self.screen_h - 1), y))

        event_type = (
            Quartz.kCGEventLeftMouseDragged
            if self.is_dragging
            else Quartz.kCGEventMouseMoved
        )
        ev = Quartz.CGEventCreateMouseEvent(
            None,
            event_type,
            (self.curr_x, self.curr_y),
            Quartz.kCGMouseButtonLeft,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def click(self):
        ev_down = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseDown,
            (self.curr_x, self.curr_y),
            Quartz.kCGMouseButtonLeft,
        )
        ev_up = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseUp,
            (self.curr_x, self.curr_y),
            Quartz.kCGMouseButtonLeft,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def double_click(self):
        for state in (1, 2):
            ev_down = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseDown,
                (self.curr_x, self.curr_y),
                Quartz.kCGMouseButtonLeft,
            )
            Quartz.CGEventSetIntegerValueField(ev_down, Quartz.kCGMouseEventClickState, state)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)

            ev_up = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseUp,
                (self.curr_x, self.curr_y),
                Quartz.kCGMouseButtonLeft,
            )
            Quartz.CGEventSetIntegerValueField(ev_up, Quartz.kCGMouseEventClickState, state)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def start_drag(self):
        if not self.is_dragging:
            self.is_dragging = True
            ev = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseDown,
                (self.curr_x, self.curr_y),
                Quartz.kCGMouseButtonLeft,
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def stop_drag(self):
        if self.is_dragging:
            self.is_dragging = False
            ev = Quartz.CGEventCreateMouseEvent(
                None,
                Quartz.kCGEventLeftMouseUp,
                (self.curr_x, self.curr_y),
                Quartz.kCGMouseButtonLeft,
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def right_click(self):
        ev_down = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventRightMouseDown,
            (self.curr_x, self.curr_y),
            Quartz.kCGMouseButtonRight,
        )
        ev_up = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventRightMouseUp,
            (self.curr_x, self.curr_y),
            Quartz.kCGMouseButtonRight,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def scroll(self, dy: int):
        if dy == 0:
            return
        ev = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitPixel, 1, int(dy)
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def zoom(self, zoom_in: bool):
        keycode = 24 if zoom_in else 27  # 24 = '=', 27 = '-'
        ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
        Quartz.CGEventSetFlags(ev_down, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)

        ev_up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
        Quartz.CGEventSetFlags(ev_up, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)


def dist2d(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def is_fist(lms, scale: float) -> bool:
    """Detecta se os 4 dedos estão dobrados na palma (punho fechado = pausar)."""
    wrist = lms[0]
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    folded = 0
    for tip, pip in zip(tips, pips):
        if dist2d(lms[tip], wrist) < dist2d(lms[pip], wrist) * 1.05:
            folded += 1
    return folded >= 4


def is_open_hand_five_fingers(lms) -> bool:
    """Detecta se Indicador, Médio, Anelar e Mindinho estão bem abertos/esticados."""
    wrist = lms[0]
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        if dist2d(lms[tip], wrist) < dist2d(lms[pip], wrist) * 1.22:
            return False
    return True


def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    # model_complexity=0 é o modelo Lite do MediaPipe: 3x mais rápido na CPU!
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    mouse = MacMouseController()
    cam = ThreadedCamera(0, CAM_W, CAM_H)
    time.sleep(0.2)

    filter_x = OneEuroFilter(min_cutoff=0.75, beta=14.0)
    filter_y = OneEuroFilter(min_cutoff=0.75, beta=14.0)

    # Estados de Pinça e Gestos
    index_pinched = False
    middle_pinched = False
    ring_pinched = False

    pinch_start_time = 0.0
    anchor_screen_x = 0.0
    anchor_screen_y = 0.0
    last_click_time = 0.0
    last_right_click_time = 0.0

    prev_scroll_y = None
    prev_zoom_spread = None
    last_zoom_time = 0.0
    prev_frame_time = time.time()
    fps_smooth = 30.0

    print("\n=== Hand Mouse macOS v2 (Alta Fluidez) ===")
    print("1. MOVER: Mova a mão aberta normalmente (a âncora fica na palma, não treme ao pinçar!).")
    print("2. CLIQUE ESQUERDO: Encoste Polegar + Indicador rapidamente.")
    print("3. DUPLO CLIQUE: Encoste Polegar + Indicador 2x rápido.")
    print("4. ARRASTAR: Segure Polegar + Indicador juntos por 0.2s e mova a mão.")
    print("5. CLIQUE DIREITO: Encoste Polegar + Dedo Médio.")
    print("6. SCROLL (Rolagem): Segure Polegar + Anelar juntos e mova a mão p/ cima ou baixo.")
    print("7. EXPANDIR / CONTRAIR (Zoom): Abra todos os dedos e afaste/aproxime Polegar e Mindinho.")
    print("8. PAUSAR: Feche a mão (punho) para descansar ou reposicionar a mão.")
    print("Pressione 'q' na janela da câmera para sair.\n")

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            now = time.time()
            dt = max(now - prev_frame_time, 1e-4)
            prev_frame_time = now
            fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1

            # Espelha o frame
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Reduz a resolução apenas para a inferência do MediaPipe (muito mais rápido)
            small_rgb = cv2.cvtColor(
                cv2.resize(frame, (PROC_W, PROC_H)), cv2.COLOR_BGR2RGB
            )
            small_rgb.flags.writeable = False
            results = hands.process(small_rgb)

            mode_text = "AGUARDANDO MAO..."
            pinch_ratio_display = 1.0
            paused = False

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                lms = hand_lms.landmark

                # Desenha esqueleto leve
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                # Escala da palma da mão (Pulso [0] até base do dedo médio [9])
                # Essa distância é super estável e não muda quando você fecha os dedos em pinça
                palm_scale = max(0.07, dist2d(lms[0], lms[9]))

                # Ponto de Âncora do Cursor: Centro estável da palma/nós dos dedos (entre 5 e 9)
                # Mover os dedos para clicar NÃO mexe esse ponto!
                anchor_raw_x = (lms[5].x * 0.6 + lms[9].x * 0.4)
                anchor_raw_y = (lms[5].y * 0.6 + lms[9].y * 0.4)

                # Desenha o ponto de âncora na mão (círculo amarelo)
                ax_px, ay_px = int(anchor_raw_x * w), int(anchor_raw_y * h)
                cv2.circle(frame, (ax_px, ay_px), 7, (0, 255, 255), -1)

                # Distâncias das pontas até o polegar (normalizadas pela palma)
                d_index = dist2d(lms[4], lms[8]) / palm_scale
                d_middle = dist2d(lms[4], lms[12]) / palm_scale
                d_ring = dist2d(lms[4], lms[16]) / palm_scale
                d_pinky = dist2d(lms[4], lms[20]) / palm_scale
                pinch_ratio_display = d_index

                # 1. Verifica Punho Fechado (Pausa / Embreagem)
                if is_fist(lms, palm_scale):
                    paused = True
                    mode_text = "PAUSADO (Punho Fechado)"
                    mouse.stop_drag()
                    index_pinched = False
                    ring_pinched = False
                    prev_scroll_y = None
                    filter_x.reset()
                    filter_y.reset()

                else:
                    # Mapeia coordenadas da caixa ativa para a tela do Mac
                    norm_x = np.clip(
                        (anchor_raw_x - BOX_X_MIN) / (BOX_X_MAX - BOX_X_MIN), 0.0, 1.0
                    )
                    norm_y = np.clip(
                        (anchor_raw_y - BOX_Y_MIN) / (BOX_Y_MAX - BOX_Y_MIN), 0.0, 1.0
                    )

                    smooth_nx = filter_x.filter(norm_x, now)
                    smooth_ny = filter_y.filter(norm_y, now)

                    target_x = smooth_nx * mouse.screen_w
                    target_y = smooth_ny * mouse.screen_h

                    # 2. Modo Scroll: Pinça Polegar + Anelar (Dedo 16)
                    if not ring_pinched and d_ring < PINCH_START:
                        ring_pinched = True
                        prev_scroll_y = anchor_raw_y
                        mouse.stop_drag()
                    elif ring_pinched and d_ring > PINCH_RELEASE:
                        ring_pinched = False
                        prev_scroll_y = None

                    if ring_pinched:
                        mode_text = "SCROLL (Mova a mao Cima/Baixo)"
                        p1 = (int(lms[4].x * w), int(lms[4].y * h))
                        p2 = (int(lms[16].x * w), int(lms[16].y * h))
                        cv2.line(frame, p1, p2, (255, 200, 0), 3)
                        if prev_scroll_y is not None:
                            dy = prev_scroll_y - anchor_raw_y
                            if abs(dy) > 0.003:
                                mouse.scroll(int(dy * 1600))
                                prev_scroll_y = anchor_raw_y

                    else:
                        # 3. Clique Direito: Pinça Polegar + Dedo Médio (Dedo 12)
                        if not middle_pinched and d_middle < PINCH_START and d_index > PINCH_START:
                            middle_pinched = True
                            if (now - last_right_click_time) > RIGHT_CLICK_COOLDOWN:
                                mouse.right_click()
                                last_right_click_time = now
                                mode_text = "CLIQUE DIREITO!"
                        elif middle_pinched and d_middle > PINCH_RELEASE:
                            middle_pinched = False

                        # 4. Clique Esquerdo / Duplo Clique / Arrastar: Pinça Polegar + Indicador (Dedo 8)
                        if not index_pinched and d_index < PINCH_START:
                            index_pinched = True
                            pinch_start_time = now
                            # Congela a posição exata no momento do toque para o clique não sair do lugar!
                            anchor_screen_x = mouse.curr_x
                            anchor_screen_y = mouse.curr_y

                        elif index_pinched and d_index > PINCH_RELEASE:
                            index_pinched = False
                            if mouse.is_dragging:
                                mouse.stop_drag()
                                mode_text = "SOLTOU ARRASTE"
                            else:
                                # Foi uma pinça rápida (< DRAG_HOLD_TIME) -> Clique simples ou duplo!
                                if (now - last_click_time) < 0.32:
                                    mouse.double_click()
                                    mode_text = "DUPLO CLIQUE!"
                                    last_click_time = 0.0
                                else:
                                    mouse.click()
                                    mode_text = "CLIQUE!"
                                    last_click_time = now

                        # Movimento do cursor e controle de arraste
                        if index_pinched:
                            p1 = (int(lms[4].x * w), int(lms[4].y * h))
                            p2 = (int(lms[8].x * w), int(lms[8].y * h))
                            cv2.circle(frame, p2, 12, (0, 255, 0), -1)
                            cv2.line(frame, p1, p2, (0, 255, 0), 3)

                            hold_duration = now - pinch_start_time
                            if hold_duration >= DRAG_HOLD_TIME:
                                mouse.start_drag()
                                mouse.move_to(target_x, target_y)
                                mode_text = "ARRASTANDO..."
                            else:
                                # Enquanto está nos primeiros 0.18s da pinça, trava o cursor no lugar
                                mouse.move_to(anchor_screen_x, anchor_screen_y)
                                mode_text = "PINCA (Segure p/ Arrastar)"
                        else:
                            mouse.move_to(target_x, target_y)
                            if mode_text == "AGUARDANDO MAO...":
                                mode_text = "MOVENDO CURSOR"

                            # 5. Gesto de Expandir / Contrair (Zoom): Mão bem aberta afastando Polegar do Mindinho
                            if is_open_hand_five_fingers(lms):
                                if prev_zoom_spread is not None and (now - last_zoom_time) > ZOOM_COOLDOWN:
                                    delta_spread = d_pinky - prev_zoom_spread
                                    if delta_spread > 0.30:
                                        mouse.zoom(True)
                                        mode_text = "EXPANDIR (Zoom +)"
                                        last_zoom_time = now
                                        prev_zoom_spread = d_pinky
                                    elif delta_spread < -0.30:
                                        mouse.zoom(False)
                                        mode_text = "CONTRAIR (Zoom -)"
                                        last_zoom_time = now
                                        prev_zoom_spread = d_pinky
                                else:
                                    prev_zoom_spread = d_pinky
                            else:
                                prev_zoom_spread = None

            else:
                mouse.stop_drag()
                index_pinched = False
                ring_pinched = False

            # ==================================================================
            # Interface Visual (HUD)
            # ==================================================================
            bx1, by1 = int(w * BOX_X_MIN), int(h * BOX_Y_MIN)
            bx2, by2 = int(w * BOX_X_MAX), int(h * BOX_Y_MAX)
            box_color = (0, 0, 255) if paused else (0, 220, 255)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)

            # Barra de proximidade da pinça (ajuda a ver quão perto está de clicar)
            bar_w = 140
            fill = int(np.clip((0.8 - pinch_ratio_display) / (0.8 - PINCH_START), 0.0, 1.0) * bar_w)
            bar_color = (0, 255, 0) if index_pinched else (0, 180, 255)
            cv2.rectangle(frame, (15, h - 30), (15 + bar_w, h - 14), (50, 50, 50), -1)
            cv2.rectangle(frame, (15, h - 30), (15 + fill, h - 14), bar_color, -1)
            cv2.rectangle(frame, (15, h - 30), (15 + bar_w, h - 14), (200, 200, 200), 1)
            cv2.putText(
                frame,
                "Forca da Pinca",
                (165, h - 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
            )

            # Topo com status e FPS
            cv2.rectangle(frame, (0, 0), (w, 38), (20, 20, 20), -1)
            status_color = (0, 100, 255) if paused else (0, 255, 140)
            cv2.putText(
                frame,
                f"{mode_text}",
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"{int(fps_smooth)} FPS | 'q' sair",
                (w - 155, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

            cv2.imshow("MacBook Hand Mouse v2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        mouse.stop_drag()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
