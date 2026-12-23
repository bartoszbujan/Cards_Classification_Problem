"""Kompozycja scen wielokartowych z dokładną anotacją (F5-T2, sekcja 5.4 planu).

Model sceny: karty leżą na płaszczyźnie stołu, a całą scenę ogląda jedna kamera
pochylona o kąt ``tilt`` od pionu. Każda karta przechodzi więc przez złożenie
``H_cam @ A_karty``: podobieństwo na płaszczyźnie (obrót, skala, położenie), a potem
homografię obrotu kamery ``K R K^-1``. Ta sama macierz przekształca obraz karty i jej
obrys, dlatego ramka wyliczona z obrysu jest dokładna. Wspólna kamera dla wszystkich kart
daje spójną perspektywę - niezależne homografie per karta wyglądałyby nienaturalnie.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from cardvision.synth.backgrounds import BackgroundPool
from cardvision.synth.cards import CARD_SIZE, CardSample, card_mask, rounded_rect_outline
from cardvision.synth.distractors import distractor_image


MAX_BACKGROUND_EXTENT = 4.0   # największy bok tła jako wielokrotność boku obrazu


def _pair(v) -> tuple[float, float]:
    lo, hi = (float(x) for x in v)
    if lo > hi:
        raise ValueError(f"Przedział odwrócony: {v}")
    return lo, hi


@dataclass(frozen=True)
class ShadowConfig:
    prob: float = 0.8
    offset: tuple[float, float] = (0.003, 0.015)    # ułamek boku obrazu
    blur: tuple[float, float] = (0.004, 0.015)      # sigma rozmycia, ułamek boku obrazu
    strength: tuple[float, float] = (0.2, 0.5)      # maksymalne przyciemnienie


@dataclass(frozen=True)
class PhotometricConfig:
    brightness: float = 0.15      # przesunięcie jasności, ułamek 255
    contrast: float = 0.2         # mnożnik kontrastu w [1 - c, 1 + c]
    temperature: float = 0.1      # przeciwne skalowanie kanałów B i R
    noise_std: tuple[float, float] = (0.0, 4.0)


@dataclass(frozen=True)
class DistractorConfig:
    """Przedmioty bez ramki w anotacji, kładzione pod kartami."""

    prob: float = 0.0                           # udział scen z przedmiotami; w scenach bez kart zawsze
    count: tuple[int, int] = (1, 4)
    height: tuple[float, float] = (0.2, 0.7)    # dłuższy bok na płaszczyźnie / bok obrazu
    aspect: tuple[float, float] = (1.0, 2.2)    # dłuższy / krótszy bok

    def __post_init__(self):
        if not 0 <= self.prob <= 1:
            raise ValueError(f"distractors.prob poza [0, 1]: {self.prob}")
        if not 1 <= self.count[0] <= self.count[1]:
            raise ValueError(f"distractors.count: {self.count}")
        if self.aspect[0] < 1:
            raise ValueError(f"distractors.aspect poniżej 1: {self.aspect}")


@dataclass(frozen=True)
class FanConfig:
    """Regularny układ zachodzących na siebie kart: wachlarz albo rząd (F7-T12)."""

    prob: float = 0.0                           # udział scen z takim układem
    count: tuple[int, int] = (2, 7)
    step_deg: tuple[float, float] = (10.0, 25.0)   # kąt między kartami wachlarza
    pivot: tuple[float, float] = (0.5, 1.0)     # środek obrotu pod środkiem karty / jej wysokość
    shift: tuple[float, float] = (0.25, 0.6)    # przesunięcie w rzędzie / szerokość karty
    jitter_deg: float = 3.0                     # niedokładność ułożenia ręką

    def __post_init__(self):
        if not 0 <= self.prob <= 1:
            raise ValueError(f"fan.prob poza [0, 1]: {self.prob}")
        if not 2 <= self.count[0] <= self.count[1]:
            raise ValueError(f"fan.count: {self.count}")


@dataclass(frozen=True)
class SynthConfig:
    image_size: int = 640
    cards_per_scene: tuple[int, int] = (1, 10)
    card_height: tuple[float, float] = (0.28, 0.65)   # wysokość karty na płaszczyźnie / bok obrazu
    min_box: float = 0.15             # najkrótszy dopuszczalny dłuższy bok ramki / bok obrazu
    tilt_deg: tuple[float, float] = (0.0, 60.0)       # pochylenie kamery od pionu
    focal: tuple[float, float] = (1.5, 1.5)           # ogniskowa / bok obrazu
    any_direction: bool = False       # losowy kierunek pochylenia; bez tego dalsza strona jest na dole
    max_occlusion: float = 0.5        # największa zasłonięta część karty
    max_attempts: int = 30            # prób ułożenia jednej karty
    corner_radius: float = 0.06       # promień zaokrąglenia / szerokość karty
    detection_share: float = 0.5      # udział wycinków ze zbioru detekcyjnego
    empty_prob: float = 0.0           # udział scen bez kart
    distractors: DistractorConfig = field(default_factory=DistractorConfig)
    fan: FanConfig = field(default_factory=FanConfig)
    shadow: ShadowConfig = field(default_factory=ShadowConfig)
    photometric: PhotometricConfig = field(default_factory=PhotometricConfig)

    def __post_init__(self):
        lo, hi = self.cards_per_scene
        if not 1 <= lo <= hi:
            raise ValueError(f"cards_per_scene: {self.cards_per_scene}")
        if not 0 <= self.tilt_deg[0] <= self.tilt_deg[1] < 85:
            raise ValueError(f"tilt_deg poza [0, 85): {self.tilt_deg}")
        if not 0 <= self.max_occlusion < 1:
            raise ValueError(f"max_occlusion poza [0, 1): {self.max_occlusion}")
        if not 0 <= self.detection_share <= 1:
            raise ValueError(f"detection_share poza [0, 1]: {self.detection_share}")
        if not 0 <= self.empty_prob <= 1:
            raise ValueError(f"empty_prob poza [0, 1]: {self.empty_prob}")

    @classmethod
    def from_dict(cls, cfg: dict) -> SynthConfig:
        cfg = dict(cfg)
        for key in ("card_height", "tilt_deg"):
            if key in cfg:
                cfg[key] = _pair(cfg[key])
        if "focal" in cfg:
            f = cfg["focal"]
            cfg["focal"] = _pair(f if isinstance(f, (list, tuple)) else (f, f))
        if "cards_per_scene" in cfg:
            cfg["cards_per_scene"] = tuple(int(v) for v in cfg["cards_per_scene"])
        if "distractors" in cfg:
            d = dict(cfg["distractors"])
            for key in ("height", "aspect"):
                if key in d:
                    d[key] = _pair(d[key])
            if "count" in d:
                d["count"] = tuple(int(v) for v in d["count"])
            cfg["distractors"] = DistractorConfig(**d)
        if "fan" in cfg:
            f = dict(cfg["fan"])
            for key in ("step_deg", "pivot", "shift"):
                if key in f:
                    f[key] = _pair(f[key])
            if "count" in f:
                f["count"] = tuple(int(v) for v in f["count"])
            cfg["fan"] = FanConfig(**f)
        if "shadow" in cfg:
            s = dict(cfg["shadow"])
            for key in ("offset", "blur", "strength"):
                if key in s:
                    s[key] = _pair(s[key])
            cfg["shadow"] = ShadowConfig(**s)
        if "photometric" in cfg:
            p = dict(cfg["photometric"])
            if "noise_std" in p:
                p["noise_std"] = _pair(p["noise_std"])
            cfg["photometric"] = PhotometricConfig(**p)
        return cls(**cfg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SynthConfig:
        with Path(path).open(encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f)["scene"])


@dataclass
class SceneCard:
    label: str
    source: str
    file: str
    rotation_deg: float
    height_frac: float                    # wysokość na płaszczyźnie / bok obrazu
    corners: list[list[float]]            # narożniki prostokąta karty: TL, TR, BR, BL
    bbox: tuple[float, float, float, float]
    visible: float = 1.0                  # niezasłonięta część karty po złożeniu sceny


@dataclass
class SceneDistractor:
    kind: str
    corners: list[list[float]]


@dataclass
class Scene:
    image: np.ndarray
    seed: int
    tilt_deg: float
    roll_deg: float
    background: str
    cards_requested: int
    cards: list[SceneCard]
    params: dict
    distractors: list[SceneDistractor] = field(default_factory=list)

    def meta(self) -> dict:
        """Parametry sceny do zapisu w ``scenes.jsonl`` (bez obrazu)."""
        d = {k: v for k, v in asdict(self).items() if k != "image"}
        d["cards"] = [asdict(c) for c in self.cards]
        return d

    def yolo_lines(self) -> str:
        s = self.image.shape[1], self.image.shape[0]
        lines = []
        for c in self.cards:
            x0, y0, x1, y1 = c.bbox
            lines.append(f"0 {(x0 + x1) / 2 / s[0]:.6f} {(y0 + y1) / 2 / s[1]:.6f} "
                         f"{(x1 - x0) / s[0]:.6f} {(y1 - y0) / s[1]:.6f}\n")
        return "".join(lines)


def camera_homography(size: int, focal: float, tilt_deg: float, roll_deg: float,
                      direction_deg: float = 0.0) -> np.ndarray:
    """Homografia widoku z góry na widok z kamery pochylonej o ``tilt_deg``.

    Obrót kamery wokół środka optycznego: ``K R K^-1``, gdzie R = obrót wokół osi
    optycznej (``roll``) złożony z pochyleniem wokół osi poziomej. Sam ``roll`` obraca stół,
    więc dalsza strona jest zawsze na dole obrazu; ``direction_deg`` obraca gotowy widok (F7-T13).
    """
    f = focal * size
    c = size / 2
    k = np.array([[f, 0, c], [0, f, c], [0, 0, 1]], np.float64)
    t, r = np.deg2rad(tilt_deg), np.deg2rad(roll_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    d = np.deg2rad(direction_deg)
    rd = np.array([[np.cos(d), -np.sin(d), 0], [np.sin(d), np.cos(d), 0], [0, 0, 1]])
    h = k @ rd @ rx @ rz @ np.linalg.inv(k)
    return h / h[2, 2]


def max_tilt(focal: float, direction_deg: float) -> float:
    """Największe pochylenie, przy którym w kadrze nie ma horyzontu (z zapasem 5 st.)."""
    d = np.deg2rad(direction_deg)
    reach = (abs(np.cos(d)) + abs(np.sin(d))) / 2   # od środka do rogu kadru w kierunku pochylenia
    return 85.0 - float(np.degrees(np.arctan(reach / focal)))


def project(h: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rzutuje punkty (N, 2); zwraca punkty i trzecią współrzędną (ujemna = za kamerą)."""
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ h.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / w[:, None], w


def background_region(h_cam_inv: np.ndarray, size: int,
                      max_extent: float = MAX_BACKGROUND_EXTENT) -> tuple[float, float, float]:
    """Kwadrat płaszczyzny stołu widoczny w kadrze: (x0, y0, bok).

    Bardzo daleka część stołu przy pochyleniu bliskim 60 st. jest obcinana do
    ``max_extent`` boków obrazu - jest tak ściśnięta perspektywą, że jej wygląd się
    nie liczy, a pełne pokrycie wymagałoby tła wielokrotnie większego od kadru.
    """
    frame = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float64)
    pts, _ = project(h_cam_inv, frame)
    c, half = size / 2, max_extent * size / 2
    pts = pts.clip(c - half, c + half)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    side = float(max(hi - lo))
    mid = (lo + hi) / 2
    return float(mid[0] - side / 2), float(mid[1] - side / 2), side


def placement_matrix(card_size: tuple[int, int], center: np.ndarray, height: float,
                     rotation_deg: float) -> np.ndarray:
    """Podobieństwo: układ wycinka karty -> płaszczyzna stołu."""
    w, h = card_size
    s = height / h
    a = np.deg2rad(rotation_deg)
    to_origin = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]], np.float64)
    rot = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0], [0, 0, 1]])
    move = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1]], np.float64)
    return move @ rot @ to_origin


def adjust_photometric(image: np.ndarray, rng: np.random.Generator,
                       cfg: PhotometricConfig) -> tuple[np.ndarray, dict]:
    """Jasność, kontrast, temperatura barwowa i szum całej sceny."""
    img = image.astype(np.float32)
    contrast = float(rng.uniform(1 - cfg.contrast, 1 + cfg.contrast))
    brightness = float(rng.uniform(-cfg.brightness, cfg.brightness) * 255)
    temperature = float(rng.uniform(-cfg.temperature, cfg.temperature))
    noise = float(rng.uniform(*cfg.noise_std))
    mean = img.mean()
    img = (img - mean) * contrast + mean + brightness
    # dodatnia temperatura = cieplej: mniej niebieskiego, więcej czerwonego (BGR)
    img[..., 0] *= 1 - temperature
    img[..., 2] *= 1 + temperature
    if noise > 0:
        img += rng.normal(0, noise, img.shape).astype(np.float32)
    params = {"contrast": contrast, "brightness": brightness, "temperature": temperature, "noise_std": noise}
    return img.clip(0, 255).astype(np.uint8), params


class SceneComposer:
    """Składa sceny z puli wycinków i teł; każda scena ma własne ziarno."""

    def __init__(self, config: SynthConfig, detection_cards: list[CardSample],
                 classification_cards: list[CardSample], backgrounds: BackgroundPool,
                 loader: Callable[[CardSample], np.ndarray]):
        if not detection_cards and not classification_cards:
            raise ValueError("Pusta pula wycinków kart")
        if backgrounds.size != config.image_size:
            raise ValueError("Rozmiar teł różni się od rozmiaru sceny")
        self.config = config
        self.detection_cards = detection_cards
        self.classification_cards = classification_cards
        self.backgrounds = backgrounds
        self.loader = loader
        radius = config.corner_radius * CARD_SIZE[0]
        self.mask = card_mask(CARD_SIZE, radius)
        self.outline = rounded_rect_outline(CARD_SIZE, radius)
        w, h = CARD_SIZE
        self.rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)

    def _pick_card(self, rng: np.random.Generator) -> CardSample:
        use_det = rng.random() < self.config.detection_share
        pool = self.detection_cards if use_det and self.detection_cards else self.classification_cards
        pool = pool or self.detection_cards
        return pool[int(rng.integers(len(pool)))]

    def _try_place(self, rng: np.random.Generator, h_cam: np.ndarray, h_cam_inv: np.ndarray,
                   item_size: tuple[int, int] = CARD_SIZE, item_outline: np.ndarray | None = None,
                   height_range: tuple[float, float] | None = None):
        """Losuje ułożenie karty lub przedmiotu; None, gdy wychodzi poza kadr."""
        cfg, size = self.config, self.config.image_size
        target = rng.uniform(0, size, 2)
        center, w = project(h_cam_inv, target[None])
        if w[0] <= 0:
            return None
        height = rng.uniform(*(height_range or cfg.card_height)) * size
        rotation = rng.uniform(0, 360)
        return self._place(h_cam, center[0], height, rotation, item_size, item_outline)

    def _place(self, h_cam: np.ndarray, center: np.ndarray, height: float, rotation: float,
               item_size: tuple[int, int] = CARD_SIZE, item_outline: np.ndarray | None = None):
        cfg, size = self.config, self.config.image_size
        h_card = h_cam @ placement_matrix(item_size, center, height, rotation)
        outline, w = project(h_card, self.outline if item_outline is None else item_outline)
        if (w <= 0).any() or outline.min() < 0 or outline.max() > size - 1:
            return None
        # przy dużym pochyleniu karty po dalszej stronie kadru robią się bardzo małe
        if (outline.max(axis=0) - outline.min(axis=0)).max() < cfg.min_box * size:
            return None
        return h_card, outline, height / size, rotation

    def _fan(self, rng: np.random.Generator, h_cam: np.ndarray, h_cam_inv: np.ndarray) -> list:
        """Ułożenia kart wachlarza lub rzędu od spodu do wierzchu; pusta lista, gdy brak miejsca."""
        cfg, size = self.config.fan, self.config.image_size
        for _ in range(self.config.max_attempts):
            n = int(rng.integers(cfg.count[0], cfg.count[1] + 1))
            height = rng.uniform(*self.config.card_height) * size
            base = rng.uniform(0, 360)
            middle, w = project(h_cam_inv, rng.uniform(0, size, 2)[None])
            index = np.arange(n) - (n - 1) / 2
            if rng.random() < 0.5:
                angles = base + index * rng.uniform(*cfg.step_deg)
                radius = rng.uniform(*cfg.pivot) * height
                a = np.deg2rad(angles)
                offsets = radius * np.stack([np.sin(a), -np.cos(a)], axis=1)
                offsets -= offsets.mean(axis=0)
            else:
                angles = np.full(n, base)
                step = rng.uniform(*cfg.shift) * height * CARD_SIZE[0] / CARD_SIZE[1]
                a = np.deg2rad(base)
                offsets = step * index[:, None] * np.array([np.cos(a), np.sin(a)])
            angles = angles + rng.uniform(-cfg.jitter_deg, cfg.jitter_deg, n)
            if w[0] <= 0:
                continue
            placed = [self._place(h_cam, middle[0] + o, height, r) for o, r in zip(offsets, angles)]
            if all(p is not None for p in placed):
                # zwykle odsłonięty jest lewy górny indeks, rzadziej karty leżą odwrotnie
                return placed if rng.random() < 0.8 else placed[::-1]
        return []

    def _place_distractors(self, rng: np.random.Generator, canvas: np.ndarray, h_cam: np.ndarray,
                           h_cam_inv: np.ndarray, add_shadow) -> tuple[np.ndarray, list[SceneDistractor]]:
        cfg, size = self.config.distractors, self.config.image_size
        items = []
        for _ in range(int(rng.integers(cfg.count[0], cfg.count[1] + 1))):
            aspect = float(rng.uniform(*cfg.aspect))
            img, kind = distractor_image(rng, aspect, photo=self.backgrounds.random_patch(rng, aspect))
            h, w = img.shape[:2]
            radius = rng.uniform(0, 0.08) * w
            mask, outline = card_mask((w, h), radius), rounded_rect_outline((w, h), radius)
            for _ in range(self.config.max_attempts):
                trial = self._try_place(rng, h_cam, h_cam_inv, (w, h), outline, cfg.height)
                if trial is not None:
                    break
            else:
                continue
            h_item = trial[0]
            canvas = add_shadow(canvas, mask, h_item)
            alpha = cv2.warpPerspective(mask, h_item, (size, size), flags=cv2.INTER_LINEAR)[..., None]
            warped = cv2.warpPerspective(img, h_item, (size, size), flags=cv2.INTER_LINEAR)
            canvas = canvas * (1 - alpha) + warped.astype(np.float32) * alpha
            corners, _ = project(h_item, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64))
            items.append(SceneDistractor(kind, np.round(corners, 2).tolist()))
        return canvas, items

    def compose(self, seed: int) -> Scene:
        cfg, size = self.config, self.config.image_size
        rng = np.random.default_rng(seed)
        tilt = float(rng.uniform(*cfg.tilt_deg))
        roll = float(rng.uniform(0, 360))
        focal, direction = cfg.focal[0], 0.0
        if cfg.focal[1] > cfg.focal[0]:
            focal = float(rng.uniform(*cfg.focal))
        if cfg.any_direction:
            direction = float(rng.uniform(0, 360))
        lo, hi = cfg.tilt_deg
        limit = max(max_tilt(focal, direction), lo)
        if limit < hi:
            tilt = lo + (tilt - lo) * (limit - lo) / (hi - lo)
        h_cam = camera_homography(size, focal, tilt, roll, direction)
        h_cam_inv = np.linalg.inv(h_cam)

        # tło też leży na stole, więc przechodzi przez tę samą kamerę. Przy dużym pochyleniu
        # kamera widzi znacznie więcej stołu niż kwadrat size x size - tło musi pokryć ten
        # obszar, inaczej resztę wypełniają lustrzane odbicia, widoczne jako symetryczne wzory
        x0, y0, side = background_region(h_cam_inv, size)
        bg, bg_name = self.backgrounds.sample(rng, side / size)
        to_plane = np.array([[side / bg.shape[1], 0, x0], [0, side / bg.shape[0], y0], [0, 0, 1]])
        canvas = cv2.warpPerspective(bg, h_cam @ to_plane, (size, size), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)

        sh = cfg.shadow
        use_shadow = rng.random() < sh.prob
        shadow_dir = rng.uniform(0, 2 * np.pi)
        shadow_offset = rng.uniform(*sh.offset) * size
        shadow_sigma = rng.uniform(*sh.blur) * size
        shadow_strength = rng.uniform(*sh.strength)
        shift = np.array([[1, 0, shadow_offset * np.cos(shadow_dir)],
                          [0, 1, shadow_offset * np.sin(shadow_dir)], [0, 0, 1]])

        def add_shadow(image: np.ndarray, mask: np.ndarray, h: np.ndarray) -> np.ndarray:
            if not use_shadow:
                return image
            shadow = cv2.warpPerspective(mask, shift @ h, (size, size), flags=cv2.INTER_LINEAR)
            shadow = cv2.GaussianBlur(shadow, (0, 0), shadow_sigma)
            return image * (1 - shadow_strength * shadow)[..., None]

        requested = int(rng.integers(cfg.cards_per_scene[0], cfg.cards_per_scene[1] + 1))
        # losowania tylko przy włączonych opcjach - konfiguracja v2 daje te same sceny co wcześniej
        if cfg.empty_prob > 0 and rng.random() < cfg.empty_prob:
            requested = 0
        distractors: list[SceneDistractor] = []
        if cfg.distractors.prob > 0 and (rng.random() < cfg.distractors.prob or requested == 0):
            canvas, distractors = self._place_distractors(rng, canvas, h_cam, h_cam_inv, add_shadow)
        cards: list[SceneCard] = []
        visible: list[np.ndarray] = []
        full_area: list[int] = []
        min_visible = 1 - cfg.max_occlusion

        fan = []
        if cfg.fan.prob > 0 and requested > 0 and rng.random() < cfg.fan.prob:
            fan = self._fan(rng, h_cam, h_cam_inv)
            requested = max(requested, len(fan))

        for i in range(requested):
            placed = None
            for _ in range(1 if i < len(fan) else cfg.max_attempts):
                trial = fan[i] if i < len(fan) else self._try_place(rng, h_cam, h_cam_inv)
                if trial is None:
                    continue
                h_card = trial[0]
                alpha = cv2.warpPerspective(self.mask, h_card, (size, size), flags=cv2.INTER_LINEAR)
                covered = alpha > 0.5
                if not covered.any():
                    continue
                if all((v & ~covered).sum() >= min_visible * a for v, a in zip(visible, full_area)):
                    placed = trial, alpha, covered
                    break
            if placed is None:
                continue
            (h_card, outline, height_frac, rotation), alpha, covered = placed
            sample = self._pick_card(rng)
            card_img = self.loader(sample)
            if card_img.shape[1::-1] != CARD_SIZE:
                card_img = cv2.resize(card_img, CARD_SIZE, interpolation=cv2.INTER_AREA)

            canvas = add_shadow(canvas, self.mask, h_card)
            warped = cv2.warpPerspective(card_img, h_card, (size, size), flags=cv2.INTER_LINEAR)
            canvas = canvas * (1 - alpha[..., None]) + warped.astype(np.float32) * alpha[..., None]

            for v in visible:
                v &= ~covered
            visible.append(covered.copy())
            full_area.append(int(covered.sum()))
            corners, _ = project(h_card, self.rect)
            x0, y0 = outline.min(axis=0)
            x1, y1 = outline.max(axis=0)
            cards.append(SceneCard(
                label=sample.label, source=sample.source, file=sample.path.name,
                rotation_deg=round(float(rotation), 2), height_frac=round(float(height_frac), 4),
                corners=np.round(corners, 2).tolist(),
                bbox=tuple(round(float(v), 2) for v in (x0, y0, x1, y1)),
            ))

        for card, v, a in zip(cards, visible, full_area):
            card.visible = round(float(v.sum()) / a, 4)

        image, photo = adjust_photometric(canvas.clip(0, 255).astype(np.uint8), rng, cfg.photometric)
        params = {"focal": round(focal, 3), "shadow": use_shadow, "shadow_strength": round(float(shadow_strength), 3),
                  **{k: round(v, 3) for k, v in photo.items()}}
        if cfg.any_direction:
            params["direction_deg"] = round(direction, 2)
        return Scene(image, seed, round(tilt, 2), round(roll, 2), bg_name, requested, cards, params,
                     distractors)
