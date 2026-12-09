"""Capture training photos from the board. Join the "ASL-Camera" WiFi first."""
import time
import urllib.request
from pathlib import Path

URL = 'http://192.168.4.1/capture'
ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / Path('data/board_captures')
COUNT = 82
INTERVAL = 0.3

while True:
    print("starting")
    label = input('\nRecording label: ').strip().lower()
    if not label:
        continue
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    print("get in postition")
    time.sleep(2)
    print("now!")
    for i in range(COUNT):
        data = urllib.request.urlopen(URL, timeout=20).read()
        (folder / f'board_{time.strftime("%Y%m%d_%H%M%S")}_{i:03d}.jpg').write_bytes(data)
        print(f'\rsaved {i + 1}/{COUNT} to', end='', flush=True)
        time.sleep(INTERVAL)
    print(f'\n{len(list(folder.glob("*.jpg")))} images in {folder}')