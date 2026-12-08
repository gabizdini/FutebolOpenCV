"""Baixa os vídeos do Roboflow Soccer AI e os pesos usados no trabalho.

Uso: python preparar.py
"""
from pathlib import Path

import gdown

VIDEOS = {
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
    "573e61_0.mp4": "1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU",
}
# Detector de bola do exemplo oficial Roboflow Sports (examples/soccer/setup.sh)
BALL_WEIGHTS = ("football-ball-detection.pt", "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V")
YOLO_WEIGHTS = ["yolo26n.pt", "yolo26n-pose.pt", "yolo26n-seg.pt", "yolo26n-depth.pt"]


def main():
    videos = Path("data/videos")
    videos.mkdir(parents=True, exist_ok=True)
    for name, file_id in VIDEOS.items():
        if not (videos / name).exists():
            gdown.download(id=file_id, output=str(videos / name))

    models = Path("models")
    models.mkdir(exist_ok=True)
    name, file_id = BALL_WEIGHTS
    if not (models / name).exists():
        gdown.download(id=file_id, output=str(models / name))

    # Os pesos YOLO26 oficiais são baixados automaticamente pela Ultralytics.
    from ultralytics import YOLO
    for weight in YOLO_WEIGHTS:
        if not (models / weight).exists():
            YOLO(weight)  # baixa para a pasta atual
            Path(weight).replace(models / weight)
    print("Vídeos e pesos prontos.")


if __name__ == "__main__":
    main()
