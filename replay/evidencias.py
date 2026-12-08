"""Segmentação, profundidade e figuras para o relatório (tarefas 5.3, 5.4 e 5.5)."""
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .video import best_match, read_frame, read_frames

PASSADOR_COR = (255, 140, 0)    # azul (BGR)
RECEBEDOR_COR = (0, 140, 255)   # laranja (BGR)
LEG_PAIRS = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]
LEG_POINTS = {11: "quadril E", 12: "quadril D", 13: "joelho E", 14: "joelho D", 15: "tornozelo E", 16: "tornozelo D"}


# ---------------------------------------------------------------- segmentação
def segment(video, frames, ids, cfg):
    """Máscaras de instância associadas aos IDs do rastreamento (por IoU da caixa).

    Retorna {quadro: {id: (x0, y0, mascara_recortada_bool)}} para economizar memória.
    """
    model = YOLO(cfg["pesos"]["segmentacao"])
    by_index = {f["quadro"]: f for f in frames}
    masks = {}
    start, end = frames[0]["quadro"], frames[-1]["quadro"]
    for index, image in read_frames(video, start, end):
        tracked = {t: b for t, b in by_index[index]["jogadores"].items() if t in ids}
        if not tracked:
            continue
        r = model.predict(image, classes=[0], imgsz=cfg["seg_imgsz"], retina_masks=True, verbose=False)[0]
        if r.masks is None:
            continue
        boxes = r.boxes.xyxy.tolist()
        for track, box in tracked.items():
            k = best_match(box, boxes, cfg["associacao_iou"])
            if k is None:
                continue
            full = r.masks.data[k].cpu().numpy() > 0.5
            ys, xs = np.nonzero(full)
            if not len(xs):
                continue
            x0, y0 = xs.min(), ys.min()
            masks.setdefault(index, {})[track] = (int(x0), int(y0), full[y0:ys.max() + 1, x0:xs.max() + 1])
    return masks


def full_mask(entry, shape):
    x0, y0, crop = entry
    m = np.zeros(shape[:2], bool)
    m[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return m


# --------------------------------------------------------------- profundidade
def depth_estimates(video, frames, moments, ids, masks, cfg, outdir):
    """Mapa de profundidade em três quadros e mediana por jogador.

    No YOLO26 Depth, valores menores indicam superfícies mais próximas da câmera.
    """
    model = YOLO(cfg["pesos"]["profundidade"])
    by_index = {f["quadro"]: f for f in frames}
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, index in moments.items():
        image = read_frame(video, index)
        depth = model.predict(image, imgsz=cfg["prof_imgsz"], verbose=False)[0].depth.data.cpu().numpy()
        if depth.shape != image.shape[:2]:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]))
        valid_all = np.isfinite(depth) & (depth > 0)
        lo, hi = np.percentile(depth[valid_all], [2, 98])
        norm = np.clip((depth - lo) / (hi - lo + 1e-6), 0, 1)
        colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        rgb = image.copy()
        for track in ids:
            box = by_index[index]["jogadores"].get(track)
            if box is None:
                rows.append({"momento": name, "quadro": index, "id": track, "mediana": "", "pixels": 0,
                             "regiao": "jogador fora do rastreamento"})
                continue
            entry = masks.get(index, {}).get(track)
            if entry is not None:
                region = full_mask(entry, image.shape) & valid_all
                kind = "mascara"
            else:  # região interna da caixa (evita bordas com gramado)
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                region = np.zeros(depth.shape, bool)
                region[y1 + int(.2 * h):y2 - int(.2 * h), x1 + int(.25 * w):x2 - int(.25 * w)] = True
                region &= valid_all
                kind = "caixa interna"
            values = depth[region]
            median = float(np.median(values)) if values.size else float("nan")
            rows.append({"momento": name, "quadro": index, "id": track, "mediana": round(median, 3),
                         "pixels": int(values.size), "regiao": kind})
            color = PASSADOR_COR if track == ids[0] else RECEBEDOR_COR
            for img in (rgb, colored):
                cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 3)
                cv2.putText(img, f"ID {track}: {median:.2f}", (int(box[0]), int(box[1]) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        _label(rgb, f"RGB - quadro {index} ({name})")
        _label(colored, "Profundidade (escuro = mais perto)")
        cv2.imwrite(str(outdir / f"{name}_{index}_rgb.jpg"), image)
        cv2.imwrite(str(outdir / f"{name}_{index}_profundidade.png"), colored)
        side = np.hstack([cv2.resize(rgb, (960, 540)), cv2.resize(colored, (960, 540))])
        cv2.imwrite(str(outdir / f"{name}_{index}_lado_a_lado.jpg"), side)
    for name in moments:
        group = [r for r in rows if r["momento"] == name and r["mediana"] != "" and not np.isnan(r["mediana"])]
        closest = min(group, key=lambda r: r["mediana"])["id"] if len(group) == 2 else ""
        for r in rows:
            if r["momento"] == name:
                r["mais_proximo"] = closest
    with open(outdir / "tabela_profundidade.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["momento", "quadro", "id", "mediana", "pixels", "regiao", "mais_proximo"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ------------------------------------------------------------------- figuras
def _label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)


def _crop_around(box, shape, scale=2.2, min_size=160):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    size = max(min_size, (box[3] - box[1]) * scale)
    x0 = int(max(0, min(shape[1] - size, cx - size / 2)))
    y0 = int(max(0, min(shape[0] - size, cy - size / 2)))
    return x0, y0, int(size)


def draw_leg_pose(img, pose, conf, color, scale=1.0, offset=(0, 0), names=False):
    """Desenha quadril-joelho-tornozelo; pontos de baixa confiança ganham um X vermelho."""
    if not pose:
        return
    pt = {i: (int((pose[i][0] - offset[0]) * scale), int((pose[i][1] - offset[1]) * scale)) for i in LEG_POINTS}
    for a, b in LEG_PAIRS:
        if pose[a][2] >= conf and pose[b][2] >= conf:
            cv2.line(img, pt[a], pt[b], color, max(2, int(scale)))
    for i, label in LEG_POINTS.items():
        r = max(3, int(scale * 1.5))
        if pose[i][2] >= conf:
            cv2.circle(img, pt[i], r, (255, 255, 255), -1)
        else:
            cv2.drawMarker(img, pt[i], (0, 0, 255), cv2.MARKER_TILTED_CROSS, r * 3, 2)
    if names:  # legenda com a confiança de cada ponto no rodapé do recorte
        y = img.shape[0] - 8 - 18 * (len(LEG_POINTS) - 1)
        for i, label in LEG_POINTS.items():
            low = pose[i][2] < conf
            text = f"{label}: {pose[i][2]:.2f}" + (" (baixa/oculto)" if low else "")
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if low else (255, 255, 255), 1)
            y += 18


def pose_moments_figure(video, frames, result, cfg, outdir, track_ball):
    """Preparação, chute e finalização do passador, com a bola marcada."""
    passer, kick = result["passador"], result["chute"]
    if passer is None or kick is None:
        return None
    by_index = {f["quadro"]: k for k, f in enumerate(frames)}
    off = cfg["pose_momentos_offset"]
    moments = [("preparacao", kick - off), ("chute", kick), ("finalizacao", kick + off)]
    tiles, report = [], []
    for name, index in moments:
        if index not in by_index:
            continue
        frame = frames[by_index[index]]
        box = frame["jogadores"].get(passer)
        if box is None:
            continue
        image = read_frame(video, index)
        x0, y0, size = _crop_around(box, image.shape)
        tile = cv2.resize(image[y0:y0 + size, x0:x0 + size], (480, 480), interpolation=cv2.INTER_CUBIC)
        scale = 480 / size
        pose = frame["poses"].get(passer)
        draw_leg_pose(tile, pose, cfg["pose_conf"], PASSADOR_COR, scale, (x0, y0), names=True)
        ball = track_ball[by_index[index]]
        if ball:
            c = (int((ball["x"] - x0) * scale), int((ball["y"] - y0) * scale))
            cv2.circle(tile, c, 10, (0, 255, 255), 2 if ball["origem"] == "estimada" else -1)
        _label(tile, f"{name} - quadro {index}")
        tiles.append(tile)
        low = [LEG_POINTS[i] for i in LEG_POINTS if not pose or pose[i][2] < cfg["pose_conf"]]
        report.append({"momento": name, "quadro": index,
                       "pontos_baixa_confianca_ou_ocultos": "; ".join(low) if pose else "pose não encontrada"})
    if tiles:
        outdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(outdir / "pose_tres_momentos.jpg"), np.hstack(tiles))
        with open(outdir / "pose_pontos.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report[0]))
            w.writeheader()
            w.writerows(report)
    return report


def box_vs_mask_figure(video, frames, masks, track, index, outdir):
    """Mesmo quadro com caixa delimitadora e com máscara; mede os pixels extras da caixa."""
    frame = next(f for f in frames if f["quadro"] == index)
    box = frame["jogadores"].get(track)
    entry = masks.get(index, {}).get(track)
    if box is None or entry is None:
        return None
    image = read_frame(video, index)
    mask = full_mask(entry, image.shape)
    x1, y1, x2, y2 = map(int, box)
    box_area = max(1, (x2 - x1) * (y2 - y1))
    inside = int(mask[y1:y2, x1:x2].sum())
    x0, y0, size = _crop_around(box, image.shape, scale=1.6, min_size=120)
    left = image.copy()
    cv2.rectangle(left, (x1, y1), (x2, y2), PASSADOR_COR, 2)
    right = image.copy()
    overlay = right.copy()
    overlay[mask] = PASSADOR_COR
    right = cv2.addWeighted(overlay, 0.55, right, 0.45, 0)
    cv2.rectangle(right, (x1, y1), (x2, y2), (255, 255, 255), 1)
    tiles = []
    for img, text in ((left, "caixa"), (right, "mascara")):
        t = cv2.resize(img[y0:y0 + size, x0:x0 + size], (480, 480), interpolation=cv2.INTER_CUBIC)
        _label(t, f"ID {track} - {text} - quadro {index}")
        tiles.append(t)
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / "caixa_vs_mascara.jpg"), np.hstack(tiles))
    stats = {"quadro": index, "id": track, "pixels_caixa": box_area, "pixels_mascara_na_caixa": inside,
             "pixels_extras_da_caixa": box_area - inside,
             "percentual_extra": round(100 * (box_area - inside) / box_area, 1)}
    with open(outdir / "caixa_vs_mascara.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats))
        w.writeheader()
        w.writerow(stats)
    return stats
