import numpy as np
import pytest

from macfluid.airfoils import naca_polygon


@pytest.mark.parametrize(
    "name",
    ["0012", "2412", "23012", "23112", "63-206", "63-412",
     "64-206", "64-212", "65-218", "63-012", "67-215"],
)
def test_naca_polygon_has_finite_chord_and_closed_airfoil(name):
    shape = naca_polygon(name, chord=0.4)
    assert shape.shape == (319, 2)
    assert np.all(np.isfinite(shape))
    assert np.isclose(shape[:, 0].min(), 0.0, atol=0.002)
    assert np.isclose(shape[:, 0].max(), 0.4, atol=0.002)
    assert shape[:, 1].max() > 0
    assert shape[:, 1].min() < 0
    np.testing.assert_allclose(shape[0], shape[-1], atol=1e-10)


def test_naca_six_series_uses_tabulated_shape():
    shape = naca_polygon("NACA 63-206", chord=1.0, points=401)
    upper = shape[:401]
    assert np.interp(0.4, upper[::-1, 0], upper[::-1, 1]) == pytest.approx(0.040422, abs=0.00002)


@pytest.mark.parametrize("name", ["21112", "999", "64A012", "62-012"])
def test_unsupported_designation_is_explicit(name):
    with pytest.raises(ValueError):
        naca_polygon(name, chord=1.0)


def test_rejects_invalid_chord_and_resolution():
    with pytest.raises(ValueError):
        naca_polygon("0012", chord=0)
    with pytest.raises(ValueError):
        naca_polygon("0012", chord=1, points=4)


def test_generic_six_series_matches_naca_tabulation_within_interpolation_error():
    from macfluid.airfoils import _six_surfaces

    for name in ("63-206", "64-206", "63-412", "64-212", "65-218"):
        generic_upper, generic_lower = _six_surfaces(name, 401)
        tabulated = naca_polygon(name, chord=1.0, points=401)
        assert np.mean(np.abs(generic_upper[::-1, 1] - tabulated[:401, 1])) < 0.0004
        assert np.mean(np.abs(generic_lower[1:, 1] - tabulated[401:, 1])) < 0.0008
