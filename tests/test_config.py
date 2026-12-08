import pytest

from src.core.config import Settings
from src.core.exceptions import ModelConfigError


def test_frame_shape_rejects_non_multiple_of_64():
    s = Settings(WORKING_HEIGHT=500, WORKING_WIDTH=512)
    with pytest.raises(ModelConfigError):
        _ = s.FRAME_SHAPE


def test_frame_bytes_matches_shape():
    s = Settings(WORKING_HEIGHT=512, WORKING_WIDTH=512)
    assert s.FRAME_BYTES == 512 * 512 * 3


def test_reid_off_by_default():
    assert Settings().REID_ENABLED is False
