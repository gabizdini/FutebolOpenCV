"""Geração do replay anotado em MP4."""
import cv2
import numpy as np

from .evidencias import PASSADOR_COR, RECEBEDOR_COR, draw_leg_pose, full_mask
from .video import read_frames

BOLA_COR = (0, 255, 255)
EVENTO_QUADROS = 12  # por quantos quadros o rótulo de evento fica na tela


def _text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def camera_motion(prev_gray, gray, players):
    """Transformação afim (quadro anterior -> atual) do fundo, para compensar a panorâmica.

    Rastreia cantos do gramado/arquibancada com fluxo óptico (Lucas-Kanade),
    ignora pontos dentro das caixas dos jogadores e estima a afim com RANSAC.
    """
    mask = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in players:
        mask[int(y1):int(y2), int(x1):int(x2)] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 12, mask=mask)
    if pts is None or len(pts) < 10:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
    ok = status.ravel() == 1
    if ok.sum() < 10:
        return None
    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    return M


def _label_box(img, text, org, scale, color, thick):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (org[0] - 8, org[1] - h - 10), (org[0] + w + 8, org[1] + 10), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def render(video, out_path, fps, frames, track, result, masks, cfg, clip_name, slow=1):
    first = frames[0]["quadro"]
    by_index = {f["quadro"]: k for k, f in enumerate(frames)}
    passer, receiver = result["passador"], result["recebedor"]
    writer = None
    trail = []      # [(x, y, origem)] nas coordenadas do quadro atual; None = lacuna
    prev_gray = None
    for index, image in read_frames(video, first, frames[-1]["quadro"]):
        k = by_index[index]
        frame = frames[k]
        if writer is None:
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        # compensação do movimento da câmera: leva a trajetória antiga para o quadro atual
        gray = cv2.cvtColor(cv2.resize(image, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and trail:
            small = [[v / 2 for v in b] for b in frame["jogadores"].values()]
            M = camera_motion(prev_gray, gray, small)
            if M is not None:
                M = M.copy()
                M[:, 2] *= 2  # translação de volta para a resolução original
                trail = [None if p is None else
                         (M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2],
                          M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2], p[2]) for p in trail]
        prev_gray = gray
        trail.append(None if track[k] is None else (track[k]["x"], track[k]["y"], track[k]["origem"]))

        # máscaras de segmentação (destaque do passador / recebedor)
        overlay = image.copy()
        for track_id, entry in masks.get(index, {}).items():
            color = PASSADOR_COR if track_id == passer else RECEBEDOR_COR
            overlay[full_mask(entry, image.shape)] = color
        image = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)

        # caixas e IDs
        for track_id, box in frame["jogadores"].items():
            x1, y1, x2, y2 = map(int, box)
            if track_id == passer:
                color, label, thick = PASSADOR_COR, f"ID {track_id} PASSADOR", 3
            elif track_id == receiver:
                color, label, thick = RECEBEDOR_COR, f"ID {track_id} RECEBEDOR", 3
            else:
                color, label, thick = (200, 200, 200), f"{track_id}", 1
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thick)
            _text(image, label, (x1, y1 - 6), 0.5 if thick == 1 else 0.7, color, 1 if thick == 1 else 2)

        # pose da perna do passador
        if passer is not None:
            draw_leg_pose(image, frame["poses"].get(passer), cfg["pose_conf"], PASSADOR_COR)

        # trajetória: linha cheia entre detecções, pontilhada onde foi estimada
        for a in range(1, len(trail)):
            p, q = trail[a - 1], trail[a]
            if p is None or q is None:
                continue
            pa, pb = (int(p[0]), int(p[1])), (int(q[0]), int(q[1]))
            if q[2] == "estimada" or p[2] == "estimada":
                if a % 2:
                    cv2.line(image, pa, pb, BOLA_COR, 2)
            else:
                cv2.line(image, pa, pb, BOLA_COR, 3)
        ball = track[k]
        if ball is not None:
            c = (int(ball["x"]), int(ball["y"]))
            if ball["origem"] == "detectada":
                cv2.circle(image, c, 9, BOLA_COR, -1)
                cv2.circle(image, c, 10, (0, 0, 0), 1)
            else:
                cv2.circle(image, c, 10, BOLA_COR, 2)
                _text(image, "estimada", (c[0] + 12, c[1] + 5), 0.5, BOLA_COR, 1)

        # painel de informações
        cv2.rectangle(image, (0, 0), (image.shape[1], 60), (0, 0, 0), -1)
        _text(image, f"{clip_name} | quadro {index} | t={index / fps:.2f}s", (12, 40), 1.0)
        if ball is None:
            _text(image, "BOLA PERDIDA", (image.shape[1] - 300, 40), 1.0, (0, 0, 255))
        elif ball["origem"] == "estimada":
            _text(image, "bola interpolada", (image.shape[1] - 330, 40), 1.0, BOLA_COR)
        legend_y = image.shape[0] - 20
        if result["status"] == "CONCLUIDO":
            info = (f"Passe: ID {passer} -> ID {receiver} | saida Q{result['saida']} | "
                    f"recepcao Q{result['recepcao']} | duracao {result['duracao']:.2f}s")
        else:
            info = f"INCONCLUSIVO: {result['motivo']}"[:120]
        cv2.rectangle(image, (0, legend_y - 34), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
        _text(image, info, (12, legend_y), 0.8)

        for event, color, label in (("saida", PASSADOR_COR, "SAIDA DA BOLA"),
                                    ("recepcao", RECEBEDOR_COR, "RECEPCAO"),
                                    ("chute", (255, 255, 255), "CHUTE (pose)")):
            q = result.get(event)
            if q is not None and q <= index < q + EVENTO_QUADROS:
                y = 110 + 50 * ["saida", "recepcao", "chute"].index(event)
                _label_box(image, f"{label} - Q{q}", (20, y), 1.2, color, 3)

        for _ in range(slow):
            writer.write(image)
    writer.release()
