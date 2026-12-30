"""Chegar ao quadro certo do vídeo, qualquer que seja o formato."""
import cv2


def loose(video):
    """Vídeo sem índice (MPEG-PS, MPEG-TS, AVCHD): saltar nele cai no quadro errado."""
    try:
        with open(str(video), "rb") as f:
            head = f.read(200)
    except OSError:
        return False
    return head[:4] in (b"\0\0\1\xba", b"\0\0\1\xb3") or head[:1] == head[188:189] == b"G" or head[4:5] == head[196:197] == b"G"


def seek(cap, n, video):
    """Deixa o próximo cap.read() no quadro n, contado desde o começo do arquivo. Falso se o vídeo acabar antes."""
    n, at = int(n), round(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if at == n:
        return True
    if not loose(video) and cap.set(cv2.CAP_PROP_POS_FRAMES, n) and round(cap.get(cv2.CAP_PROP_POS_FRAMES)) == n:
        return True
    # Lê em ordem: é mais lento, mas não erra.
    at = round(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if at > n or not loose(video):
        cap.open(str(video))
        at = 0
    while at < n:
        if not cap.grab():
            return False
        at += 1
    return True
