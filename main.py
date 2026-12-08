"""Replay de futebol com OpenCV e Ultralytics YOLO - TP2 de Computação Gráfica.

Comandos:
  python main.py analisar --clipe ajuste
  python main.py analisar --clipe avaliacao
  python main.py experimento-bola --clipe ajuste
  python main.py avaliar --clipe avaliacao
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from replay.video import video_info

CONFIG = Path("config.json")
CACHE_KEYS = ["pesos", "rastreador", "jogador_imgsz", "jogador_conf", "bola_classe", "bola_imgsz",
              "bola_conf", "bola_roi", "pose_imgsz", "pose_max_jogadores", "associacao_iou"]


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def clip(cfg, name):
    c = cfg["clipes"][name]
    if c["fim"] <= c["inicio"]:
        raise SystemExit(f"Defina inicio e fim do clipe '{name}' em config.json.")
    return Path(c["video"]), c["inicio"], c["fim"]


def observations(cfg, name, video, start, end, redo):
    from replay.observe import numpy_free, observe

    key = hashlib.sha256(json.dumps([str(video), start, end, {k: cfg[k] for k in CACHE_KEYS}],
                                    sort_keys=True).encode()).hexdigest()[:16]
    path = Path("outputs") / name / "observacoes.json"
    if path.exists() and not redo:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["chave"] == key:
            print("Observações carregadas do cache.")
            frames = data["quadros"]
            for f in frames:
                f["jogadores"] = {int(t): b for t, b in f["jogadores"].items()}
                f["poses"] = {int(t): p for t, p in f["poses"].items()}
            return frames
    frames = observe(video, start, end, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chave": key, "quadros": numpy_free(frames)}), encoding="utf-8")
    return frames


def analisar(name, redo=False, slow=1):
    import ultralytics

    from replay import evidencias
    from replay.passe import ball_track, identify_pass, lost_frames
    from replay.render import render

    cfg = load_config()
    video, start, end = clip(cfg, name)
    info = video_info(video)
    fps = info["fps"]
    out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)

    frames = observations(cfg, name, video, start, end, redo)
    result = identify_pass(frames, fps, cfg)
    track = ball_track(frames, cfg["lacuna_max"])
    lost = lost_frames(frames, track)
    print(f"Resultado: {result['status']} | passador {result['passador']} | recebedor {result['recebedor']} | "
          f"saída {result['saida']} | recepção {result['recepcao']} | duração {result['duracao']}")
    if result["motivo"]:
        print("Motivo/observação:", result["motivo"])
    print(f"Quadros sem detecção de bola: {len(lost['sem_deteccao'])}/{len(frames)}")

    ids = [t for t in (result["passador"], result["recebedor"]) if t is not None]
    print("Segmentação...")
    masks = evidencias.segment(video, frames, set(ids), cfg) if ids else {}

    if result["saida"] is not None and result["recepcao"] is not None:
        moments = {"saida": result["saida"], "trajeto": (result["saida"] + result["recepcao"]) // 2,
                   "recepcao": result["recepcao"]}
    else:
        moments = {"inicio": start, "meio": (start + end) // 2, "fim": end}
    print("Profundidade...")
    depth_rows = evidencias.depth_estimates(video, frames, moments, ids, masks, cfg, out / "profundidade")
    print("Figuras de pose e segmentação...")
    pose_report = evidencias.pose_moments_figure(video, frames, result, cfg, out / "figuras", track)
    seg_stats = None
    for track_id, index in ((result["passador"], result["chute"]), (result["passador"], result["saida"]),
                            (result["recebedor"], result["recepcao"])):
        if track_id is not None and index is not None:
            seg_stats = evidencias.box_vs_mask_figure(video, frames, masks, track_id, index, out / "figuras")
            if seg_stats:
                break
    print("Replay...")
    render(video, out / "replay.mp4", fps, frames, track, result, masks, cfg, name, slow)

    with open(out / "resultado.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clipe", "id_passador", "id_recebedor", "quadro_saida", "quadro_recepcao",
                    "duracao_segundos", "resultado"])
        status = "concluido" if result["status"] == "CONCLUIDO" else f"inconclusivo: {result['motivo']}"
        w.writerow([name, _blank(result["passador"]), _blank(result["recebedor"]), _blank(result["saida"]),
                    _blank(result["recepcao"]), _blank(result["duracao"]), status])
    (out / "analise.json").write_text(json.dumps({
        "clipe": name, "video": str(video), "inicio": start, "fim": end, "fps": fps,
        "ultralytics": ultralytics.__version__, "parametros": cfg, "passe": result,
        "bola_perdida": lost, "momentos_profundidade": moments, "profundidade": depth_rows,
        "pose": pose_report, "caixa_vs_mascara": seg_stats,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Saídas em {out}")


def _blank(v):
    return "" if v is None else v


def experimento_bola(name):
    from replay.observe import ball_experiment

    cfg = load_config()
    video, start, end = clip(cfg, name)
    configs = [
        ("yolo26n generico (classe sports ball), 640 px, conf 0.25", cfg["pesos"]["deteccao"], 32, 640, 0.25),
        ("yolo26n generico, 1280 px, conf 0.25", cfg["pesos"]["deteccao"], 32, 1280, 0.25),
        ("yolo26n generico, 1280 px, conf 0.05", cfg["pesos"]["deteccao"], 32, 1280, 0.05),
        ("detector de bola Roboflow, 1280 px, conf 0.15", cfg["pesos"]["bola"], 0, 1280, 0.15),
    ]
    rows = ball_experiment(video, start, end, cfg, configs)
    out = Path("outputs") / name / "experimento_bola.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Tabela salva em {out}")


def avaliar(name):
    """Compara o resultado automático com a anotação manual (anotacoes_manuais.csv)."""
    cfg = load_config()
    fps = video_info(clip(cfg, name)[0])["fps"]
    manual = next((r for r in csv.DictReader(open("anotacoes_manuais.csv", encoding="utf-8"))
                   if r["clipe"] == name), None)
    if manual is None:
        raise SystemExit(f"Sem anotação manual para '{name}'. Rode: python anotar.py --clipe {name}")
    out = Path("outputs") / name
    auto = json.loads((out / "analise.json").read_text(encoding="utf-8"))["passe"]
    frames = {f["quadro"]: f for f in json.loads((out / "observacoes.json").read_text(encoding="utf-8"))["quadros"]}

    def id_at(index, x, y):
        boxes = frames[int(index)]["jogadores"]
        inside = [(b[3] - b[1], int(t)) for t, b in boxes.items() if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(inside)[1] if inside else None

    m_saida, m_rec = int(manual["quadro_saida"]), int(manual["quadro_recepcao"])
    m_passer = id_at(m_saida, float(manual["passador_x"]), float(manual["passador_y"]))
    m_receiver = id_at(m_rec, float(manual["recebedor_x"]), float(manual["recebedor_y"]))
    m_dur = (m_rec - m_saida) / fps

    def diff(a, b):
        return "" if a is None or b is None else round(a - b, 3)

    rows = [
        ["medida", "referencia_manual", "automatico", "diferenca_auto_menos_manual"],
        ["passador (ID)", m_passer, auto["passador"],
         "" if auto["passador"] is None else ("correto" if auto["passador"] == m_passer else "incorreto")],
        ["recebedor (ID)", m_receiver, auto["recebedor"],
         "" if auto["recebedor"] is None else ("correto" if auto["recebedor"] == m_receiver else "incorreto")],
        ["quadro de saida", m_saida, auto["saida"], diff(auto["saida"], m_saida)],
        ["quadro de recepcao", m_rec, auto["recepcao"], diff(auto["recepcao"], m_rec)],
        ["duracao (s)", round(m_dur, 3), auto["duracao"], diff(auto["duracao"], m_dur)],
    ]
    with open(out / "avaliacao.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    for r in rows:
        print(" | ".join(str(c) for c in r))


def manual_reference(name):
    cfg = load_config()
    manual = next((r for r in csv.DictReader(open("anotacoes_manuais.csv", encoding="utf-8"))
                   if r["clipe"] == name), None)
    frames = {f["quadro"]: f for f in json.loads(
        (Path("outputs") / name / "observacoes.json").read_text(encoding="utf-8"))["quadros"]}

    def id_at(index, x, y):
        boxes = frames[int(index)]["jogadores"]
        inside = [(b[3] - b[1], int(t)) for t, b in boxes.items() if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(inside)[1] if inside else None

    saida, rec = int(manual["quadro_saida"]), int(manual["quadro_recepcao"])
    return cfg, {
        "passador": id_at(saida, float(manual["passador_x"]), float(manual["passador_y"])),
        "recebedor": id_at(rec, float(manual["recebedor_x"]), float(manual["recebedor_y"])),
        "saida": saida, "recepcao": rec, "duracao": round((rec - saida) / video_info(clip(cfg, name)[0])["fps"], 3),
    }


def evidencias_referencia(name):
    """Evidências visuais usando os quadros e IDs da anotação manual.

    Usado quando o resultado automático é inconclusivo: o resultado oficial
    (resultado.csv) não muda; estas figuras ficam em referencia_manual/ e são
    rotuladas como referência manual.
    """
    from replay import evidencias
    from replay.passe import ball_track, leg_motion
    from replay.render import render

    cfg, ref = manual_reference(name)
    video, start, end = clip(cfg, name)
    fps = video_info(video)["fps"]
    frames = observations(cfg, name, video, start, end, False)
    track = ball_track(frames, cfg["lacuna_max"])
    out = Path("outputs") / name / "referencia_manual"
    ids = [t for t in (ref["passador"], ref["recebedor"]) if t is not None]
    by_q = {f["quadro"]: k for k, f in enumerate(frames)}
    motions = {}
    for q in range(ref["saida"] - 4, ref["saida"] + 2):
        k = by_q.get(q)
        if k:
            m = leg_motion(frames[k - 1], frames[k], ref["passador"], cfg["pose_conf"])
            if m is not None:
                motions[q] = m
    result = {**ref, "chute": max(motions, key=motions.get) if motions else ref["saida"],
              "status": "CONCLUIDO", "motivo": ""}
    print("Referência:", result)
    masks = evidencias.segment(video, frames, set(ids), cfg)
    moments = {"saida": ref["saida"], "trajeto": (ref["saida"] + ref["recepcao"]) // 2, "recepcao": ref["recepcao"]}
    rows = evidencias.depth_estimates(video, frames, moments, ids, masks, cfg, out / "profundidade")
    evidencias.pose_moments_figure(video, frames, result, cfg, out / "figuras", track)
    for track_id, index in ((ref["passador"], result["chute"]), (ref["passador"], ref["saida"]),
                            (ref["recebedor"], ref["recepcao"])):
        if evidencias.box_vs_mask_figure(video, frames, masks, track_id, index, out / "figuras"):
            break
    render(video, out / "replay_referencia.mp4", fps, frames, track, result, masks, cfg,
           f"{name} (eventos da REFERENCIA MANUAL)")
    for r in rows:
        print(r)
    print(f"Saídas em {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["analisar", "experimento-bola", "avaliar", "evidencias-referencia"])
    p.add_argument("--clipe", required=True, choices=["ajuste", "avaliacao"])
    p.add_argument("--refazer", action="store_true", help="ignora o cache de observações")
    p.add_argument("--lento", type=int, default=1, help="repete cada quadro N vezes no MP4 (câmera lenta)")
    a = p.parse_args()
    if a.comando == "analisar":
        analisar(a.clipe, a.refazer, a.lento)
    elif a.comando == "experimento-bola":
        experimento_bola(a.clipe)
    elif a.comando == "evidencias-referencia":
        evidencias_referencia(a.clipe)
    else:
        avaliar(a.clipe)


if __name__ == "__main__":
    main()
