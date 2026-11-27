"""Phase 0 tests: config + reproducibility utils."""

from traficops.config import Settings, get_settings
from traficops.utils.seeds import set_global_seed


def test_settings_defaults():
    s = Settings()
    assert s.random_seed == 42
    assert s.database_url.startswith("postgresql+psycopg://")


def test_get_settings_cached():
    assert get_settings() is get_settings()


def test_set_global_seed_deterministic():
    import random

    set_global_seed(123)
    a = [random.random() for _ in range(3)]
    set_global_seed(123)
    b = [random.random() for _ in range(3)]
    assert a == b