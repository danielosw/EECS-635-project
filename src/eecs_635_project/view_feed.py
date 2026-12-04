# view_camera.py   (pip install opencv-python numpy)
import urllib.request
import cv2
import numpy as np

while True:
    data = urllib.request.urlopen('http://192.168.4.1/capture', timeout=5).read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    cv2.imshow('', cv2.resize(img, (480, 480)))
    if cv2.waitKey(1) == 27:  # Esc
        break
cv2.destroyAllWindows()