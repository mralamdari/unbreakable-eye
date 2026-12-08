import numpy as np

from src.engine.zones import Zone, polygon_or_default


def test_normalized_polygon_scales_to_pixels():
    z = Zone(
        zone_id=1,
        camera_id=1,
        name="area",
        polygon=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        zone_type="area",
    )
    z.init_sv_zones(1920, 1080)
    assert z._sv_zone is not None


def test_line_zone_uses_line_not_polygon():
    z = Zone(
        zone_id=2,
        camera_id=1,
        name="Entrance",
        polygon=np.array([[0.2, 0.85], [0.8, 0.85]], dtype=np.float32),
        zone_type="line",
    )
    z.init_sv_zones(1920, 1080)
    assert z._line_zone is not None
    assert z._sv_zone is None


def test_malformed_polygon_falls_back():
    bad = np.array([[0.0, 0.0]], dtype=np.float32)
    assert len(polygon_or_default(bad)) >= 3
