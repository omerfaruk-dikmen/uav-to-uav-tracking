"""Her ZeroMQ mesajı iki parça taşır: UTF-8 JSON kare mesajı ve JPEG."""

import json

import cv2
import numpy as np
import zmq

from .messages import valid_frame_message


MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_MESSAGE_BYTES = 256 * 1024


class ProtocolError(ValueError):
    """Uzunluğu veya içeriği geçersiz paket."""


def send_frame(sock: zmq.Socket, frame, message: dict, quality: int = 85,
               max_bytes: int = MAX_FRAME_BYTES):
    if not valid_frame_message(message):
        raise ProtocolError("Gönderilecek kare mesajı biçime uymuyor.")
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ProtocolError("Görüntü JPEG olarak kodlanamadı.")
    payload = encoded.tobytes()
    if not 0 < len(payload) <= min(max_bytes, MAX_FRAME_BYTES):
        raise ProtocolError(f"JPEG boyutu izin verilen sınırı aşıyor: {len(payload)}")
    data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(data) > MAX_MESSAGE_BYTES:
        raise ProtocolError(f"JSON kare mesajı boyut sınırını aşıyor: {len(data)}")
    sock.send_multipart([data, payload])


def receive_frame(sock: zmq.Socket, max_bytes: int = MAX_FRAME_BYTES):
    """Görüntüyü ve doğrulanmış kare mesajını döndürür."""
    parts = sock.recv_multipart()
    if len(parts) != 2:
        raise ProtocolError("ZeroMQ mesajı iki parça içermeli: JSON ve JPEG.")
    data, payload = parts
    if not 0 < len(data) <= MAX_MESSAGE_BYTES:
        raise ProtocolError(f"Geçersiz JSON paket uzunluğu: {len(data)}")
    if not 0 < len(payload) <= min(max_bytes, MAX_FRAME_BYTES):
        raise ProtocolError(f"Geçersiz JPEG paket uzunluğu: {len(payload)}")
    try:
        message = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ProtocolError("Kare paketi okunabilir bir UTF-8 JSON değil.") from exc
    if not valid_frame_message(message):
        raise ProtocolError("Geçersiz JSON kare mesajı.")
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ProtocolError("Gelen paket okunabilir bir JPEG değil.")
    if frame.shape[1] != message["goruntu"]["w"] or frame.shape[0] != message["goruntu"]["h"]:
        raise ProtocolError("JPEG boyutu mesajdaki görüntü boyutuyla uyuşmuyor.")
    return frame, message
