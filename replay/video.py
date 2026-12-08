"""Leitura de vídeo e utilidades geométricas compartilhadas."""
import math

import cv2


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir o vídeo: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "quadros": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "largura": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "altura": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def read_frames(path, start, end):
    """Gera (índice, quadro) de start até end, inclusive.

    Lê sequencialmente desde o quadro 0 para garantir que a numeração
    corresponda exatamente ao vídeo de origem.
    """
    cap = cv2.VideoCapture(str(path))
    index = 0
    while index <= end:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"O vídeo terminou antes do quadro {end}.")
        if index >= start:
            yield index, frame
        index += 1
    cap.release()


def read_frame(path, wanted):
    for _, frame in read_frames(path, wanted, wanted):
        return frame


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def height(box):
    return max(1.0, box[3] - box[1])


def dist(p, q):
    return math.dist(p[:2], q[:2])


def best_match(target_box, boxes, minimum):
    """Índice da caixa com maior IoU em relação a target_box (ou None)."""
    best, best_score = None, minimum
    for index, box in enumerate(boxes):
        score = iou(target_box, box)
        if score >= best_score:
            best, best_score = index, score
    return best
