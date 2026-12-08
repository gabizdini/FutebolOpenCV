"""Observações por quadro: jogadores rastreados, bola e pose (tarefas 5.1, 5.2 e 5.3)."""
import time

import numpy as np
from ultralytics import YOLO

from .video import best_match, dist, height, read_frames


def _log(msg):
    print(msg, flush=True)


def track_players(video, start, end, cfg):
    """Detecta pessoas com YOLO26 e mantém IDs com ByteTrack (persist=True)."""
    model = YOLO(cfg["pesos"]["deteccao"])  # instância nova = rastreador reiniciado por trecho
    players = {}
    for index, frame in read_frames(video, start, end):
        result = model.track(
            frame, persist=True, tracker=cfg["rastreador"], classes=[0],
            conf=cfg["jogador_conf"], imgsz=cfg["jogador_imgsz"], verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            players[index] = {int(t): [round(v, 1) for v in b] for t, b in zip(ids, boxes.xyxy.tolist())}
        else:
            players[index] = {}
    return players


def _predict_ball(model, image, cfg, imgsz, offset=(0, 0)):
    result = model.predict(image, conf=cfg["bola_conf"], imgsz=imgsz, verbose=False,
                           classes=[cfg["bola_classe"]])[0]
    if result.boxes is None or not len(result.boxes):
        return []
    out = []
    for (x, y, w, h), c in zip(result.boxes.xywh.tolist(), result.boxes.conf.tolist()):
        out.append((x + offset[0], y + offset[1], w, h, c))
    return out


def detect_ball(video, start, end, cfg):
    """Detecta a bola em cada quadro e escolhe um único candidato.

    Para economizar tempo em CPU, quando a bola foi vista há poucos quadros o
    detector roda primeiro numa janela (ROI) em resolução nativa ao redor da
    última posição; se nada for encontrado ali, roda no quadro inteiro.
    Entre vários candidatos, a pontuação combina confiança e distância à
    última posição conhecida.
    """
    model = YOLO(cfg["pesos"]["bola"])
    roi = cfg["bola_roi"]
    balls = {}
    last, last_index = None, -999
    for index, frame in read_frames(video, start, end):
        gap = index - last_index
        candidates = []
        if roi and last is not None and gap <= 3:
            H, W = frame.shape[:2]
            x0 = int(min(max(0, last[0] - roi / 2), W - roi))
            y0 = int(min(max(0, last[1] - roi / 2), H - roi))
            candidates = _predict_ball(model, frame[y0:y0 + roi, x0:x0 + roi], cfg, roi, (x0, y0))
        if not candidates:
            candidates = _predict_ball(model, frame, cfg, cfg["bola_imgsz"])
        if not candidates:
            balls[index] = None
            continue
        tolerance = 0.035 * frame.shape[1]
        def score(c):
            s = c[4]
            if last is not None and gap <= 3:
                s -= 0.16 * min(dist(c, last) / (tolerance * gap), 2)
            return s
        best = max(candidates, key=score)
        balls[index] = [round(best[0], 1), round(best[1], 1), round(best[2], 1), round(best[4], 3)]
        last, last_index = best, index
    return balls


def _crop(frame, box, pad_ratio=0.3):
    x1, y1, x2, y2 = box
    pad = max(8, (y2 - y1) * pad_ratio)
    H, W = frame.shape[:2]
    left, top = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    right, bottom = int(min(W, x2 + pad)), int(min(H, y2 + pad))
    return frame[top:bottom, left:right], left, top


def estimate_pose(video, start, end, players, balls, cfg):
    """Roda o YOLO Pose em recortes ampliados dos jogadores perto da bola.

    Os jogadores ocupam poucos pixels no quadro inteiro; recortar e ampliar
    melhora muito a localização de quadril, joelho e tornozelo.
    """
    model = YOLO(cfg["pesos"]["pose"])
    poses = {}
    indices = list(range(start, end + 1))
    for index, frame in read_frames(video, start, end):
        poses[index] = {}
        nearby = [balls[i] for i in indices if abs(i - index) <= 3 and balls.get(i)]
        if not nearby or not players.get(index):
            continue
        ranked = []
        for track, box in players[index].items():
            foot = ((box[0] + box[2]) / 2, box[3])
            score = min(dist(foot, b) for b in nearby) / height(box)
            if score <= 1.5:
                ranked.append((score, track))
        for _, track in sorted(ranked)[:cfg["pose_max_jogadores"]]:
            box = players[index][track]
            crop, left, top = _crop(frame, box)
            result = model.predict(crop, conf=0.2, imgsz=cfg["pose_imgsz"], verbose=False)[0]
            if result.keypoints is None or result.boxes is None or not len(result.boxes):
                continue
            boxes = [[a + left, b + top, c + left, d + top] for a, b, c, d in result.boxes.xyxy.tolist()]
            match = best_match(box, boxes, cfg["associacao_iou"])
            if match is None:
                continue
            kp = result.keypoints.data[match].tolist()
            poses[index][track] = [[round(x + left, 1), round(y + top, 1), round(c, 3)] for x, y, c in kp]
    return poses


def observe(video, start, end, cfg):
    t0 = time.time()
    _log(f"[1/3] Jogadores + ByteTrack, quadros {start}-{end}")
    players = track_players(video, start, end, cfg)
    _log(f"[2/3] Bola ({time.time() - t0:.0f}s)")
    balls = detect_ball(video, start, end, cfg)
    _log(f"[3/3] Pose em recortes ({time.time() - t0:.0f}s)")
    poses = estimate_pose(video, start, end, players, balls, cfg)
    _log(f"Observações prontas em {time.time() - t0:.0f}s")
    return [
        {"quadro": i, "jogadores": players[i], "bola": balls[i], "poses": poses[i]}
        for i in range(start, end + 1)
    ]


def ball_experiment(video, start, end, cfg, configs):
    """Conta em quantos quadros cada configuração encontra a bola (tarefa 5.1)."""
    rows = []
    for name, weights, cls, imgsz, conf in configs:
        model = YOLO(weights)
        found, false_like = 0, 0
        t0 = time.time()
        for index, frame in read_frames(video, start, end):
            r = model.predict(frame, classes=[cls], conf=conf, imgsz=imgsz, verbose=False)[0]
            n = 0 if r.boxes is None else len(r.boxes)
            found += n > 0
            false_like += n > 1
        total = end - start + 1
        rows.append({
            "configuracao": name, "quadros_com_bola": found, "total": total,
            "quadros_com_varios_candidatos": false_like,
            "segundos_por_quadro": round((time.time() - t0) / total, 2),
        })
        _log(str(rows[-1]))
    return rows


def numpy_free(obj):
    if isinstance(obj, dict):
        return {str(k): numpy_free(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [numpy_free(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
