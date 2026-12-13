from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixtures_dir() -> Path:
    """Katalog z małymi plikami testowymi (obrazy, anotacje)."""
    return REPO_ROOT / "tests" / "fixtures"
