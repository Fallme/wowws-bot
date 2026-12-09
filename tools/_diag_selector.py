import sys
sys.path.insert(0,'.')
import cv2
import port_navigator as pn
from core.window import find_game_window, ensure_game_window_foreground
from core.ocr import RapidOcrBackend
wins=find_game_window()
if not wins:
    print('no game window'); raise SystemExit
hwnd=wins[0][0]
ensure_game_window_foreground(hwnd)
img=pn._capture(hwnd)
print('client', img.shape)
cv2.imwrite('data/selector_diag.png', img)
b=RapidOcrBackend()
print('selector?', pn.in_battle_type_selector(img, backend=b))
tr=b.recognize(img[:int(img.shape[0]*.4), :])
print([ (t.text, round(t.confidence,2)) for t in tr ][:25])
