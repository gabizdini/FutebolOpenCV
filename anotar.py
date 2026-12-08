"""Anotação manual do lance (referência para a avaliação).

Uso: python anotar.py --clipe avaliacao

Teclas:
  D / A   avança / volta 1 quadro        L / J   avança / volta 1 segundo
  S       marca o quadro atual como SAÍDA e pede um clique no PASSADOR
  R       marca o quadro atual como RECEPÇÃO e pede um clique no RECEBEDOR
  W       salva em anotacoes_manuais.csv      Q / Esc  sai
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from replay.video import read_frames

FIELDS = ["clipe", "quadro_saida", "passador_x", "passador_y", "quadro_recepcao", "recebedor_x", "recebedor_y"]
SCALE = 0.66


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clipe", required=True)
    name = p.parse_args().clipe
    c = json.loads(Path("config.json").read_text(encoding="utf-8"))["clipes"][name]
    start = c["inicio"]
    print("Carregando quadros...")
    frames = [f for _, f in read_frames(c["video"], c["inicio"], c["fim"])]
    note = {"clipe": name}
    state = {"k": 0, "waiting": None}

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and state["waiting"]:
            who = state["waiting"]
            note[f"{who}_x"], note[f"{who}_y"] = round(x / SCALE), round(y / SCALE)
            print(f"{who}: ({note[f'{who}_x']}, {note[f'{who}_y']})")
            state["waiting"] = None

    cv2.namedWindow("anotar")
    cv2.setMouseCallback("anotar", on_click)
    while True:
        k = state["k"]
        img = cv2.resize(frames[k], None, fx=SCALE, fy=SCALE)
        msg = f"quadro {start + k} | saida={note.get('quadro_saida', '-')} recepcao={note.get('quadro_recepcao', '-')}"
        if state["waiting"]:
            msg += f" | CLIQUE NO {state['waiting'].upper()}"
        cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("anotar", img)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        step = {ord("d"): 1, ord("a"): -1, ord("l"): 25, ord("j"): -25}.get(key)
        if step:
            state["k"] = min(len(frames) - 1, max(0, k + step))
        elif key == ord("s"):
            note["quadro_saida"] = start + k
            state["waiting"] = "passador"
        elif key == ord("r"):
            note["quadro_recepcao"] = start + k
            state["waiting"] = "recebedor"
        elif key == ord("w"):
            if not all(f in note for f in FIELDS):
                print("Faltam campos:", [f for f in FIELDS if f not in note])
                continue
            path = Path("anotacoes_manuais.csv")
            rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))] if path.exists() else []
            rows = [r for r in rows if r["clipe"] != name] + [note]
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            print("Anotação salva em", path)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
