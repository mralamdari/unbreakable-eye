import os

import pytest

os.environ.setdefault("SECRET_KEY", "test-secret")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("REID_ENABLED", "false")


@pytest.fixture
def fake_conn():
    """Minimal stand-in for a psycopg2 connection."""

    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **k):
            pass

        def fetchone(self):
            return None

        def fetchall(self):
            return []

    class _Conn:
        def cursor(self):
            return _Cur()

        def commit(self):
            pass

    return _Conn()
