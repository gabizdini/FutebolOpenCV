"""Trajetória da bola e identificação do passe (tarefas 5.2 e 5.6).

Todas as distâncias são divididas pela altura aparente do jogador, para que
os limiares valham tanto para atletas perto quanto longe da câmera.
"""
from .video import dist, height

HIP, KNEE, ANKLE = (11, 12), (13, 14), (15, 16)


def ball_track(frames, max_gap):
    """Lista por quadro: {'x','y','origem'} com origem 'detectada' ou 'estimada', ou None.

    Lacunas de até max_gap quadros entre duas detecções são preenchidas por
    interpolação linear e marcadas como 'estimada'.
    """
    track = [None] * len(frames)
    seen = [k for k, f in enumerate(frames) if f["bola"]]
    for k in seen:
        b = frames[k]["bola"]
        track[k] = {"x": b[0], "y": b[1], "origem": "detectada"}
    for a, b in zip(seen, seen[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            pa, pb = frames[a]["bola"], frames[b]["bola"]
            for step in range(1, gap + 1):
                t = step / (gap + 1)
                track[a + step] = {"x": pa[0] + t * (pb[0] - pa[0]),
                                   "y": pa[1] + t * (pb[1] - pa[1]), "origem": "estimada"}
    return track


def lost_frames(frames, track):
    return {
        "sem_deteccao": [f["quadro"] for f in frames if not f["bola"]],
        "sem_posicao": [f["quadro"] for f, b in zip(frames, track) if b is None],
    }


def feet(frame, track_id, pose_conf):
    box = frame["jogadores"][track_id]
    pose = frame["poses"].get(track_id)
    points = []
    if pose:
        points = [pose[i][:2] for i in ANKLE if pose[i][2] >= pose_conf]
    if not points:
        points = [((box[0] + box[2]) / 2, box[3])]
    return points


def foot_distance(frame, track_id, ball, pose_conf):
    if track_id not in frame["jogadores"] or ball is None:
        return None
    point = (ball["x"], ball["y"])
    h = height(frame["jogadores"][track_id])
    return min(dist(f, point) for f in feet(frame, track_id, pose_conf)) / h


def owner(frame, ball, pose_conf, margin):
    """Jogador mais próximo da bola, se não houver empate com o segundo."""
    if ball is None:
        return None
    ranked = sorted((foot_distance(frame, t, ball, pose_conf), t) for t in frame["jogadores"])
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin:
        return None
    return ranked[0]


def leg_motion(before, after, track_id, pose_conf):
    """Deslocamento de joelho/tornozelo relativo ao quadril entre dois quadros."""
    p0, p1 = before["poses"].get(track_id), after["poses"].get(track_id)
    if not p0 or not p1 or track_id not in before["jogadores"] or track_id not in after["jogadores"]:
        return None
    h0, h1 = height(before["jogadores"][track_id]), height(after["jogadores"][track_id])
    best = None
    for hip, knee, ankle in zip(HIP, KNEE, ANKLE):
        if min(p[j][2] for p in (p0, p1) for j in (hip, knee, ankle)) < pose_conf:
            continue
        for joint in (knee, ankle):
            a = ((p0[joint][0] - p0[hip][0]) / h0, (p0[joint][1] - p0[hip][1]) / h0)
            b = ((p1[joint][0] - p1[hip][0]) / h1, (p1[joint][1] - p1[hip][1]) / h1)
            move = dist(a, b)
            best = move if best is None else max(best, move)
    return best


def _result(**kw):
    base = {"passador": None, "recebedor": None, "saida": None, "recepcao": None,
            "chute": None, "duracao": None, "status": "INCONCLUSIVO", "motivo": "",
            "pose_confirmou_chute": False, "recepcao_estimada": False}
    base.update(kw)
    return base


def identify_pass(frames, fps, cfg):
    contact, release = cfg["contato"], cfg["afastamento"]
    pose_conf, margin = cfg["pose_conf"], cfg["margem_empate"]
    min_flight = max(2, round(cfg["voo_minimo_s"] * fps))
    track = ball_track(frames, cfg["lacuna_max"])
    n = len(frames)

    def d(k, t):
        return foot_distance(frames[k], t, track[k], pose_conf)

    fallback = None
    best = _result(motivo="Nenhum quadro com a bola saindo do pé de um jogador que a dominava.")
    for k in range(3, n - 2):
        if any(track[j] is None for j in (k - 1, k, k + 1)):
            continue
        prev_owner = owner(frames[k - 1], track[k - 1], pose_conf, margin)
        if prev_owner is None or prev_owner[0] > contact:
            continue
        passer = prev_owner[1]
        # Não exigimos posse longa: passes de primeira tocam a bola em um único quadro.
        s1, s2 = d(k, passer), d(k + 1, passer)
        if s1 is None or s2 is None or s1 <= contact or s2 < release or s2 <= s1:
            continue
        b0, b1 = track[k - 1], track[k]
        ball_speed = dist((b0["x"], b0["y"]), (b1["x"], b1["y"])) / height(frames[k]["jogadores"][passer])
        if ball_speed < cfg["movimento_min"]:
            continue
        motions = {frames[j]["quadro"]: leg_motion(frames[j - 1], frames[j], passer, pose_conf)
                   for j in range(max(1, k - 4), min(n, k + 2))}
        valid = {q: m for q, m in motions.items() if m is not None}
        kick = max(valid, key=valid.get) if valid else frames[k]["quadro"]
        leg_ok = bool(valid) and max(valid.values()) >= cfg["perna_min"]

        reception = _find_reception(frames, track, k, passer, min_flight, cfg, d)
        candidate = dict(passador=passer, saida=frames[k]["quadro"], chute=kick,
                         pose_confirmou_chute=leg_ok, **reception)
        if candidate.get("recepcao") is not None:
            candidate["duracao"] = round((candidate["recepcao"] - candidate["saida"]) / fps, 3)
            candidate["status"] = "CONCLUIDO"
        result = _result(**candidate)
        if leg_ok:
            if result["status"] == "CONCLUIDO":
                return result
            best = result
        elif fallback is None:
            fallback = result
    if best["passador"] is None and fallback is not None:
        # Sem pose confiável da perna: usamos apenas bola + rastreamento e avisamos.
        fallback["motivo"] = (fallback["motivo"] + " " if fallback["motivo"] else "") + \
            "Saída estimada sem confirmação da pose (pernas ocultas ou com baixa confiança)."
        return fallback
    return best


def _find_reception(frames, track, k, passer, min_flight, cfg, d):
    contact = cfg["contato"]
    n = len(frames)
    for j in range(k + 1, n - 1):
        if track[j] is None:
            missing = [frames[i]["quadro"] for i in range(j, n) if track[i] is None]
            stop = next((frames[i]["quadro"] for i in range(j, n) if track[i] is not None), None)
            span = f"{missing[0]}–{stop - 1}" if stop else f"{missing[0]} até o fim do trecho"
            return {"recebedor": None, "recepcao": None,
                    "motivo": f"Bola perdida durante a trajetória (quadros {span}); recepção não verificável."}
        cand = owner(frames[j], track[j], cfg["pose_conf"], cfg["margem_empate"])
        if cand is None or cand[0] > contact or cand[1] == passer:
            continue
        receiver = cand[1]
        if j - k < min_flight:
            continue
        before = d(j - 1, receiver) if track[j - 1] else None
        if before is not None and before <= contact:
            continue  # já estava colado à bola antes: provavelmente cruzou a trajetória
        after = d(j + 1, receiver) if track[j + 1] else None
        b_prev, b_now, b_next = track[j - 1], track[j], track[j + 1]
        changed = False
        if b_prev and b_next:
            vin = (b_now["x"] - b_prev["x"], b_now["y"] - b_prev["y"])
            vout = (b_next["x"] - b_now["x"], b_next["y"] - b_now["y"])
            changed = dist(vin, vout) >= max(0.6 * (vin[0] ** 2 + vin[1] ** 2) ** 0.5, 1)
        if (after is not None and after <= contact * 1.3) or changed:
            return {"recebedor": receiver, "recepcao": frames[j]["quadro"],
                    "recepcao_estimada": track[j]["origem"] == "estimada"}
    return {"recebedor": None, "recepcao": None,
            "motivo": "A bola saiu do passador, mas nenhum primeiro contato de outro jogador foi verificado no trecho."}
