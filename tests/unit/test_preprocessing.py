from pathlib import Path

import numpy as np
import pytest
import yaml

from cardvision.preprocessing.basic import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessConfig,
    bgr_to_rgb,
    letterbox,
    normalize,
    preprocess,
    resize,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIZE = (160, 224)   # (szer., wys.) jak w configs/pipeline/default.yaml

# (wysokość, szerokość) - poziome, pionowe, kwadrat, skrajnie wąskie i 1x1
SHAPES = [(480, 640), (640, 480), (300, 300), (1, 1), (1, 500), (500, 1), (300, 7), (2000, 3000)]


def _image(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _content_bbox(out: np.ndarray, pad_value: int) -> tuple[int, int, int, int]:
    """Prostokąt (x0, y0, x1, y1) pikseli różnych od marginesu."""
    ys, xs = np.nonzero(np.any(out != pad_value, axis=-1))
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


@pytest.mark.parametrize("h,w", SHAPES)
def test_letterbox_output_size(h, w):
    out, tf = letterbox(_image(h, w), SIZE)
    assert out.shape == (SIZE[1], SIZE[0], 3)
    assert out.dtype == np.uint8
    assert tf.src_size == (w, h) and tf.dst_size == SIZE


@pytest.mark.parametrize("h,w", [(480, 640), (640, 480), (300, 300), (2000, 3000), (89, 57)])
def test_letterbox_keeps_aspect_ratio(h, w):
    # obraz bez wartości 114, żeby treść dało się odróżnić od marginesu
    img = np.full((h, w, 3), 200, np.uint8)
    out, tf = letterbox(img, SIZE, pad_value=114)
    x0, y0, x1, y1 = _content_bbox(out, 114)
    cw, ch = x1 - x0, y1 - y0
    # treść wypełnia jeden wymiar, a drugi wynika z proporcji z dokładnością do zaokrąglenia
    if cw == SIZE[0]:
        assert abs(ch - cw * h / w) <= 0.5 + 1e-9
    else:
        assert ch == SIZE[1] and abs(cw - ch * w / h) <= 0.5 + 1e-9
    # wyśrodkowanie
    assert abs(x0 - (SIZE[0] - x1)) <= 1 and abs(y0 - (SIZE[1] - y1)) <= 1
    assert (x0, y0) == (tf.pad_x, tf.pad_y)


def test_letterbox_card_shaped_image_has_no_padding():
    img = np.full((224, 160, 3), 200, np.uint8)
    out, tf = letterbox(img, SIZE)
    assert (tf.pad_x, tf.pad_y) == (0, 0)
    np.testing.assert_array_equal(out, img)


def test_letterbox_grayscale():
    out, _ = letterbox(np.full((50, 100), 7, np.uint8), SIZE)
    assert out.shape == (SIZE[1], SIZE[0])


@pytest.mark.parametrize("h,w", SHAPES)
@pytest.mark.parametrize("fn", [letterbox, resize])
def test_points_roundtrip(fn, h, w):
    _, tf = fn(_image(h, w), SIZE)
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 1, (50, 2)) * (w, h)
    pts = np.vstack([pts, [[0, 0], [w, h], [w, 0], [0, h]]])
    np.testing.assert_allclose(tf.inverse(tf.forward(pts)), pts, atol=1e-9)
    np.testing.assert_allclose(tf.forward(tf.inverse(tf.forward(pts))), tf.forward(pts), atol=1e-9)


@pytest.mark.parametrize("h,w", SHAPES)
def test_image_corners_map_to_content_corners(h, w):
    """Narożniki oryginału trafiają dokładnie w narożniki treści po letterboxie."""
    img = np.full((h, w, 3), 200, np.uint8)
    out, tf = letterbox(img, SIZE)
    x0, y0, x1, y1 = _content_bbox(out, 114)
    np.testing.assert_allclose(tf.forward([[0, 0], [w, h]]), [[x0, y0], [x1, y1]], atol=1e-9)


def test_known_letterbox_mapping():
    # 640x480 -> skala 0,25 -> 160x120, margines pionowy (224 - 120) / 2 = 52
    _, tf = letterbox(_image(480, 640), SIZE)
    assert (tf.scale_x, tf.scale_y, tf.pad_x, tf.pad_y) == (0.25, 0.25, 0, 52)
    np.testing.assert_allclose(tf.forward([[320, 240]]), [[80, 112]])
    np.testing.assert_allclose(tf.inverse([[80, 112]]), [[320, 240]])


def test_pixel_lands_where_transform_says():
    """Wyróżniony piksel oryginału ląduje tam, gdzie wskazuje forward()."""
    img = np.zeros((400, 600, 3), np.uint8)
    img[200:220, 300:320] = 255
    out, tf = letterbox(img, SIZE, pad_value=0)
    cx, cy = tf.forward([[310, 210]])[0]
    assert out[int(cy), int(cx)].min() > 200


def test_boxes_roundtrip_and_clip():
    _, tf = letterbox(_image(480, 640), SIZE)
    boxes = np.array([[10, 20, 300, 400], [0, 0, 640, 480]], float)
    np.testing.assert_allclose(tf.boxes_inverse(tf.boxes_forward(boxes)), boxes, atol=1e-9)
    # ramka sięgająca w margines letterboxu jest przycinana do oryginału
    clipped = tf.boxes_inverse([[-5, 0, 170, 224]])
    np.testing.assert_allclose(clipped, [[0, 0, 640, 480]])
    unclipped = tf.boxes_inverse([[-5, 0, 170, 224]], clip=False)
    assert unclipped[0, 0] < 0 and unclipped[0, 3] > 480


def test_resize_fills_target_without_padding():
    out, tf = resize(_image(480, 640), SIZE)
    assert out.shape == (224, 160, 3)
    assert (tf.pad_x, tf.pad_y) == (0, 0)
    assert tf.scale_x == pytest.approx(160 / 640) and tf.scale_y == pytest.approx(224 / 480)


@pytest.mark.parametrize("shape", [(0, 10, 3), (10, 0, 3), (5,)])
def test_invalid_images(shape):
    with pytest.raises(ValueError):
        letterbox(np.zeros(shape, np.uint8), SIZE)
    with pytest.raises(ValueError):
        resize(np.zeros(shape, np.uint8), SIZE)


def test_bgr_to_rgb():
    img = np.zeros((2, 2, 3), np.uint8)
    img[..., 0] = 255   # niebieski w BGR
    assert bgr_to_rgb(img)[0, 0].tolist() == [0, 0, 255]


def test_normalize_modes():
    img = np.array([[[0, 128, 255]]], np.uint8)
    unit = normalize(img, "unit")
    assert unit.dtype == np.float32
    np.testing.assert_allclose(unit, [[[0, 128 / 255, 1]]], rtol=1e-6)
    expected = (np.array([0, 128 / 255, 1]) - IMAGENET_MEAN) / IMAGENET_STD
    np.testing.assert_allclose(normalize(img, "imagenet")[0, 0], expected, rtol=1e-5)
    assert normalize(img, "none") is img
    with pytest.raises(ValueError):
        normalize(img, "minmax")


def test_imagenet_mean_maps_to_zero():
    mean_pixel = np.round(np.array(IMAGENET_MEAN) * 255).astype(np.uint8).reshape(1, 1, 3)
    assert np.abs(normalize(mean_pixel, "imagenet")).max() < 0.01


def test_preprocess_pipeline():
    img = np.zeros((480, 640, 3), np.uint8)
    img[..., 2] = 255   # czerwony w BGR
    out, tf = preprocess(img, PreprocessConfig(normalization="unit"))
    assert out.shape == (224, 160, 3) and out.dtype == np.float32
    # po konwersji do RGB czerwony jest w kanale 0
    np.testing.assert_allclose(out[112, 80], [1, 0, 0])
    assert tf.pad_y == 52


def test_config_from_repo_yaml():
    data = yaml.safe_load((REPO_ROOT / "configs" / "pipeline" / "default.yaml").read_text("utf-8"))
    cfg = PreprocessConfig.from_dict(data["preprocessing"])
    assert cfg.size == SIZE
    assert cfg.mode == "letterbox" and cfg.normalization == "imagenet"


@pytest.mark.parametrize(
    "cfg",
    [{"mode": "crop"}, {"normalization": "x"}, {"size": [0, 10]}, {"size": [1, 2, 3]}, {"sizee": [1, 1]}],
)
def test_config_rejects_invalid(cfg):
    with pytest.raises(ValueError):
        PreprocessConfig.from_dict(cfg)
