from collections import Counter, deque

import cv2
import numpy as np
import requests

BOARD = 'http://192.168.4.1'
SMOOTH = 5
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

session = requests.Session()
recent = deque(maxlen=SMOOTH)
while True:
    reply = session.get(f'{BOARD}/frame', timeout=5)
    if reply.status_code != 200 or 'X-Points' not in reply.headers:
        print(f'Board answered /frame with HTTP {reply.status_code}: is the on-board main.cpp flashed?')
        break
    view = cv2.resize(cv2.imdecode(np.frombuffer(reply.content, np.uint8), cv2.IMREAD_COLOR), (480, 480),
                      interpolation=cv2.INTER_NEAREST)
    label, conf = reply.headers['X-Label'], float(reply.headers['X-Confidence'])
    points = np.array([float(v) for v in reply.headers['X-Points'].split(',')]).reshape(21, 2)
    recent.append(label)
    stable, votes = Counter(recent).most_common(1)[0]
    shown = stable if votes > SMOOTH // 2 else '...'

    if label != 'nothing':
        px = [(int(x * 480), int(y * 480)) for x, y in points]
        for a, b in BONES:
            cv2.line(view, px[a], px[b], (0, 200, 0), 2)
        for p in px:
            cv2.circle(view, p, 3, (255, 255, 255), -1)
    cv2.putText(view, f'{shown}   (now: {label} {conf:.2f})', (8, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 200, 0), 2)
    cv2.putText(view, f'board: {reply.headers["X-Ms"]} ms per frame', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    cv2.imshow('', view)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cv2.destroyAllWindows()
