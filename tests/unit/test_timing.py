import pytest

from cardvision.utils import timing
from cardvision.utils.timing import StageTimer


@pytest.fixture
def clock(monkeypatch):
    """Zegar sterowany ręcznie - test nie zależy od obciążenia maszyny."""
    now = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    return now


def test_stages_in_order_and_summed(clock):
    timer = StageTimer()
    for name, seconds in [("detekcja", 0.5), ("prostowanie", 0.25), ("detekcja", 0.125)]:
        with timer.stage(name):
            clock[0] += seconds
        clock[0] += 1.0     # czas poza etapami nie jest liczony
    assert list(timer.times_ms.items()) == [("detekcja", 625.0), ("prostowanie", 250.0)]
    assert timer.total_ms == 875.0


def test_time_recorded_when_stage_fails(clock):
    timer = StageTimer()
    with pytest.raises(RuntimeError):
        with timer.stage("detekcja"):
            clock[0] += 0.5
            raise RuntimeError
    assert timer.times_ms == {"detekcja": 500.0}


def test_times_are_a_copy():
    timer = StageTimer()
    timer.times_ms["x"] = 1.0
    assert timer.times_ms == {} and timer.total_ms == 0
