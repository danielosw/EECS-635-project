"""Capture training photos from the board. Join the "ASL-Camera" WiFi first."""
import time
import urllib.request
from pathlib import Path

URL = 'http://192.168.4.1/capture'
OUT = Path('../../data/board_captures')
COUNT = 200
INTERVAL = 0.3

while True:
    label = input('\nRecording label: ').strip().lower()
    if not label:
        continue
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    time.sleep(2)
    for i in range(COUNT):
        data = urllib.request.urlopen(URL, timeout=5).read()
        (folder / f'board_{time.strftime("%Y%m%d_%H%M%S")}_{i:03d}.jpg').write_bytes(data)
        print(f'\rsaved {i + 1}/{COUNT}', end='', flush=True)
        time.sleep(INTERVAL)
    print(f'\n{len(list(folder.glob("*.jpg")))} images in {folder}')