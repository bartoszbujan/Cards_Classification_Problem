"""Prostowanie perspektywy karty do kanonicznego wycinka w pionie, ze ścieżką awaryjną."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cardvision.detection.base import Detection
from cardvision.geometry.corners import CornerConfig, find_corners, order_corners
from cardvision.geometry.pose import orient_by_shape
from cardvision.preprocessing.basic import letterbox

# warpPerspective nie ma interpolacji uśredniającej, więc przy dużym zmniejszeniu
# obraz jest najpierw prostowany w większej skali, a potem zmniejszany INTER_AREA
MAX_SUPERSAMPLE = 4


@dataclass(frozen=True)
class RectifyConfig:
    size: tuple[int, int] = (160, 224)   # (szerokość, wysokość) wycinka, proporcja ~1:1,4
    crop_margin: float = 0.05            # margines cropu awaryjnego jako ułamek boku ramki
    pad_value: int = 114                 # tło letterboxu w cropie awaryjnym
    # wybór orientacji według kształtu karty (F7-T13): ogniskowa jako ułamek dłuższego boku obrazu;
    # None - o orientacji decyduje krótszy bok na zdjęciu
    orient_focal: float | None = 1.0
    card_size: tuple[float, float] = (63.0, 88.0)   # mm, liczy się tylko proporcja

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError(f"Nieprawidłowy rozmiar {self.size}")
        if not 0 <= self.crop_margin < 1:
            raise ValueError(f"crop_margin musi być w [0, 1), jest {self.crop_margin}")
        if self.orient_focal is not None and not self.orient_focal > 0:
            raise ValueError(f"orient_focal musi być > 0, jest {self.orient_focal}")
        if len(self.card_size) != 2 or min(self.card_size) <= 0:
            raise ValueError(f"Nieprawidłowe wymiary karty {self.card_size}")

    @classmethod
    def from_dict(cls, cfg: dict) -> RectifyConfig:
        cfg = dict(cfg)
        if "size" in cfg:
            cfg["size"] = tuple(int(v) for v in cfg["size"])
        if "card_size" in cfg:
            cfg["card_size"] = tuple(float(v) for v in cfg["card_size"])
        return cls(**cfg)


@dataclass(frozen=True, eq=False)
class RectifiedCard:
    image: np.ndarray                 # BGR, rozmiar z RectifyConfig.size
    rectified: bool                   # False - crop awaryjny bez korekcji perspektywy
    method: str                       # polygon | min_area_rect | crop
    corners: np.ndarray | None        # narożniki użyte do prostowania (obraz źródłowy)
    homography: np.ndarray | None     # 3x3, obraz źródłowy -> wycinek


def warp_card(image: np.ndarray, corners: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Prostuje czworokąt o uporządkowanych narożnikach (TL, TR, BR, BL) do ``size``.

    Zwraca wycinek i homografię odwzorowującą obraz źródłowy na wycinek.
    """
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    dst_w, dst_h = size
    # długość boków źródła decyduje o skali pośredniej
    src_h = max(np.linalg.norm(c[3] - c[0]), np.linalg.norm(c[2] - c[1]))
    k = int(np.clip(np.floor(src_h / dst_h), 1, MAX_SUPERSAMPLE))
    big = np.array([[0, 0], [dst_w * k, 0], [dst_w * k, dst_h * k], [0, dst_h * k]], np.float32)

    h_big = cv2.getPerspectiveTransform(c, big)
    out = cv2.warpPerspective(image, h_big, (dst_w * k, dst_h * k), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    if k > 1:
        out = cv2.resize(out, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    homography = np.diag([1 / k, 1 / k, 1.0]) @ h_big
    return out, homography / homography[2, 2]


def crop_card(image: np.ndarray, bbox, config: RectifyConfig) -> np.ndarray:
    """Crop awaryjny: ramka z marginesem, obcięta do obrazu; poziomy obrót o 90 stopni do pionu."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = bbox
    mx, my = (x1 - x0) * config.crop_margin, (y1 - y0) * config.crop_margin
    x0, y0 = max(0, int(np.floor(x0 - mx))), max(0, int(np.floor(y0 - my)))
    x1, y1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Ramka poza obrazem: {bbox}")
    crop = image[y0:y1, x0:x1]
    if crop.shape[1] > crop.shape[0]:
        # ta sama konwencja co order_corners: karta zawsze w pionie
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    out, _ = letterbox(crop, config.size, config.pad_value)
    return out


def rectify(image: np.ndarray, detection: Detection, config: RectifyConfig | None = None,
            corner_config: CornerConfig | None = None) -> RectifiedCard:
    """Kanoniczny wycinek karty z detekcji.

    Narożniki brane są z detekcji, a gdy ich nie ma - wyznaczane z konturu. Bez
    czworokąta (YOLO bez konturu, kontur nieprostokątny) wynikiem jest crop z ramki
    z flagą ``rectified=False``; flaga trafia do wyników, żeby w E5 sprawdzić,
    jak często prostowanie się udaje.
    """
    cfg = config or RectifyConfig()
    quad_corners, method = None, None
    if detection.corners is not None:
        try:
            quad_corners, method = order_corners(detection.corners), "polygon"
        except ValueError:
            pass
    if quad_corners is None and detection.contour is not None:
        quad = find_corners(detection.contour, corner_config)
        if quad is not None:
            quad_corners, method = quad.corners, quad.method

    if quad_corners is not None:
        # min_area_rect nie niesie informacji o perspektywie
        if cfg.orient_focal is not None and method == "polygon":
            h, w = image.shape[:2]
            quad_corners = orient_by_shape(quad_corners, (w, h), cfg.orient_focal * max(w, h), cfg.card_size)
        out, homography = warp_card(image, quad_corners, cfg.size)
        return RectifiedCard(out, True, method, np.asarray(quad_corners, np.float64), homography)
    return RectifiedCard(crop_card(image, detection.bbox, cfg), False, "crop", None, None)
