"""
Обнаружение камер в локальной сети:
  - USB/веб-камеры, подключённые к серверу
  - IP-камеры через WS-Discovery (ONVIF, Hikvision и др.)
"""
import asyncio
import logging
import re
import socket
import uuid

import cv2

logger = logging.getLogger(__name__)

_WS_DISCOVERY_ADDR = "239.255.255.250"
_WS_DISCOVERY_PORT = 3702

_PROBE_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope
  xmlns:dn="http://www.onvif.org/ver10/network/wsdl"
  xmlns="http://www.w3.org/2003/05/soap-envelope"
  xmlns:wsa="http://schemas.xmlsoap.org/ws/2004/08/addressing"
  xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
  <Header>
    <wsa:MessageID>uuid:{msg_uuid}</wsa:MessageID>
    <wsa:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</wsa:To>
    <wsa:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</wsa:Action>
  </Header>
  <Body>
    <d:Probe>
      <d:Types>dn:NetworkVideoTransmitter</d:Types>
    </d:Probe>
  </Body>
</Envelope>"""


async def discover_usb_cameras() -> list[dict]:
    """Перебирает индексы 0-9 и возвращает открывшиеся камеры."""
    cameras: list[dict] = []

    def _probe(idx: int) -> dict | None:
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            return None
        ret, _ = cap.read()
        cap.release()
        if not ret:
            return None
        return {
            "name": f"Веб-камера {idx}",
            "url": str(idx),
            "type": "usb",
        }

    loop = asyncio.get_running_loop()
    results = await asyncio.gather(
        *[loop.run_in_executor(None, _probe, i) for i in range(10)]
    )
    cameras = [r for r in results if r is not None]
    return cameras


async def discover_onvif_cameras(timeout: float = 3.0) -> list[dict]:
    """
    WS-Discovery broadcast — находит ONVIF-совместимые камеры в LAN.
    Возвращает список с RTSP URL вида rtsp://<ip>:554/Streaming/Channels/101.
    """
    cameras: list[dict] = []
    msg = _PROBE_TEMPLATE.format(msg_uuid=uuid.uuid4()).encode()
    seen_ips: set[str] = set()

    def _run() -> list[dict]:
        result: list[dict] = []
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(timeout)
            sock.sendto(msg, (_WS_DISCOVERY_ADDR, _WS_DISCOVERY_PORT))

            while True:
                try:
                    data, addr = sock.recvfrom(65535)
                    ip = addr[0]
                    if ip in seen_ips:
                        continue
                    seen_ips.add(ip)

                    text = data.decode("utf-8", errors="ignore")
                    xaddrs = re.findall(r"<[^:>]*:?XAddrs>(.*?)</[^:>]*:?XAddrs>", text)
                    onvif_url = xaddrs[0].strip().split()[0] if xaddrs else None

                    result.append({
                        "name": f"IP Камера {ip}",
                        "url": f"rtsp://{ip}:554/Streaming/Channels/101",
                        "type": "rtsp",
                        "onvif_url": onvif_url,
                    })
                except socket.timeout:
                    break
        except OSError as exc:
            logger.warning("ONVIF discovery error: %s", exc)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
        return result

    loop = asyncio.get_running_loop()
    cameras = await loop.run_in_executor(None, _run)
    return cameras


async def discover_all_cameras() -> list[dict]:
    usb, onvif = await asyncio.gather(discover_usb_cameras(), discover_onvif_cameras())
    return usb + onvif
