import csv
import json

import numpy as np
import pytest

from cardvision.io.image_source import read_image
from cardvision.io.writers import (CSV_FIELDS, _font, card_label, draw_result, write_csv,
                                   write_image, write_json)
from cardvision.labels import SUIT_SYMBOLS
from cardvision.pipeline.result import CardResult, CardStatus, FrameResult


def _card(bbox=(50, 60, 120, 160), **kwargs):
    args = dict(det_confidence=0.9, top_k=(("10H", 0.934), ("9H", 0.05)), rectified=False)
    return CardResult(bbox=bbox, **{**args, **kwargs})


def _result(*cards, source="zdjęcie ż.jpg"):
    return FrameResult((300, 200), cards, {"detekcja": 5.0}, source=source)


def _image():
    return np.full((200, 300, 3), 128, np.uint8)


def test_label():
    assert card_label(_card()) == "10♥ 93%"
    assert card_label(_card(status=CardStatus.UNCERTAIN)) == "? 10♥ / 9♥"


def test_font_has_suit_symbols():
    # brakujący znak czcionka rysuje jako ten sam pusty prostokąt
    missing = bytes(_font(20).getmask("\uffff"))
    glyphs = {bytes(_font(20).getmask(s)) for s in SUIT_SYMBOLS.values()}
    assert len(glyphs) == 4 and missing not in glyphs


def test_draw_does_not_modify_input():
    image = _image()
    out = draw_result(image, _result(_card()))
    assert (image == 128).all()
    assert out.shape == image.shape and out.dtype == np.uint8
    assert (out[100, 50] != 128).any()      # lewy bok ramki
    assert (out[100, 85] == 128).all()      # środek karty zostaje widoczny


def test_draw_uses_corners_when_rectified():
    corners = [[85, 60], [120, 110], [85, 160], [50, 110]]
    out = draw_result(_image(), _result(_card(rectified=True, corners=corners)))
    assert (out[60, 85] != 128).any()
    assert (out[150, 50] == 128).all()      # róg ramki, poza obrysem karty


@pytest.mark.parametrize("bbox", [(0, 0, 60, 90), (240, 0, 300, 90), (270, 180, 300, 200),
                                  (0, 0, 300, 200)])
def test_label_fits_in_image(bbox):
    # podpis ma pełny rozmiar niezależnie od położenia karty przy krawędzi
    def white(b):
        return (draw_result(_image(), _result(_card(b))) == 255).all(axis=2).sum()
    assert white(bbox) == pytest.approx(white((50, 60, 120, 160)), rel=0.1)


def test_draw_without_cards_and_size_mismatch():
    assert (draw_result(_image(), _result()) == 128).all()
    with pytest.raises(ValueError, match="nie pasuje"):
        draw_result(np.zeros((10, 10, 3), np.uint8), _result())


def test_image_round_trip_with_polish_path(tmp_path):
    path = write_image(tmp_path / "wyjście" / "kółko.png", _image())
    np.testing.assert_array_equal(read_image(path), _image())


def test_unknown_image_format(tmp_path):
    with pytest.raises(ValueError, match="format"):
        write_image(tmp_path / "a.xyz", _image())
    assert not (tmp_path / "a.xyz").exists()


def test_json(tmp_path):
    results = [_result(_card()), _result(source="pusty.jpg")]
    text = write_json(tmp_path / "żółw" / "wyniki.json", results).read_text(encoding="utf-8")
    assert json.loads(text) == [r.to_dict() for r in results]
    assert "zdjęcie ż.jpg" in text


def test_csv(tmp_path):
    results = [_result(_card(warnings=["obraz nieostry", "zbyt słabe oświetlenie"]), _card()),
               _result(source="pusty.jpg")]
    path = write_csv(tmp_path / "żółw" / "wyniki.csv", results)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0] == {
        "source": "zdjęcie ż.jpg", "card_index": "0", "card": "10H", "confidence": "0.934",
        "status": "nieoceniona", "score": "", "det_confidence": "0.9", "x0": "50.0", "y0": "60.0",
        "x1": "120.0", "y1": "160.0", "rectified": "False", "top_k": "10H:0.9340 9H:0.0500",
        "warnings": "obraz nieostry; zbyt słabe oświetlenie",
    }


def test_csv_uncertain_card_is_not_reported_as_recognized(tmp_path):
    card = _card(status=CardStatus.UNCERTAIN, score=0.884)
    path = write_csv(tmp_path / "a.csv", [_result(card)])
    with path.open(encoding="utf-8-sig", newline="") as f:
        row, = csv.DictReader(f)
    assert (row["card"], row["status"], row["score"]) == ("", "niepewna", "0.884")
    assert row["top_k"] == "10H:0.9340 9H:0.0500"


def test_csv_without_cards_has_header(tmp_path):
    path = write_csv(tmp_path / "a.csv", [_result()])
    assert path.read_text(encoding="utf-8-sig").strip() == ",".join(CSV_FIELDS)
