import numpy as np

from macfluid import render_dye


def test_render_dye_uint8_shape_and_range():
    dye = np.zeros((6, 4, 3), dtype=np.float64)
    dye[0, 0] = np.array([0.1, 0.5, 2.0])
    image = render_dye(dye)
    assert image.dtype == np.uint8
    assert image.shape == (6, 4, 3)
    assert np.min(image) >= 0
    assert np.max(image) <= 255
