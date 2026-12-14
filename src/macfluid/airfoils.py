"""NACA airfoil polygon coordinates in chord-relative physical units.

Five 6-series sections use original ordinates from PDAS Appendix III
(https://www.pdas.com/sections6.html). Other conventional 63–67 sections
use the PDAS conformal-mapping data and the standard a=1 mean line.
"""

from __future__ import annotations

import re

import numpy as np

from ._naca6_data import TABLES


# x/c, upper y/c, lower y/c, from the first tabulation of each PDAS section.
_SIX_SERIES = {
    "63-412": """0 0 0; .005 .012546 -.007440; .0075 .014864 -.009286;
.0125 .018660 -.011989; .025 .025801 -.016438; .05 .036464 -.022292;
.075 .044636 -.026441; .1 .051333 -.029624; .15 .061866 -.034278;
.2 .069620 -.037340; .25 .075164 -.039132; .3 .078815 -.039834;
.35 .080623 -.039408; .4 .080624 -.037825; .45 .078936 -.035169;
.5 .075761 -.031634; .55 .071289 -.027421; .6 .065694 -.022723;
.65 .059106 -.017705; .7 .051680 -.012568; .75 .043600 -.007565;
.8 .035058 -.002984; .85 .026284 .000796; .9 .017493 .003306;
.95 .008870 .003803; 1 0 0""",
    "63-206": """0 0 0; .005 .005770 -.004345; .0075 .006988 -.005234;
.0125 .008950 -.006505; .025 .012564 -.008607; .05 .017896 -.011388;
.075 .021995 -.013364; .1 .025356 -.014883; .15 .030650 -.017111;
.2 .034560 -.018588; .25 .037393 -.019462; .3 .039289 -.019832;
.35 .040296 -.019687; .4 .040422 -.019004; .45 .039714 -.017815;
.5 .038250 -.016186; .55 .036116 -.014205; .6 .033399 -.011961;
.65 .030161 -.009529; .7 .026466 -.006992; .75 .022400 -.004469;
.8 .018056 -.002098; .85 .013548 -.000069; .9 .009003 .001359;
.95 .004535 .001789; 1 0 0""",
    "64-206": """0 0 0; .005 .005641 -.004233; .0075 .006840 -.005102;
.0125 .008748 -.006322; .025 .012200 -.008266; .05 .017282 -.010793;
.075 .021219 -.012601; .1 .024480 -.014017; .15 .029708 -.016172;
.2 .033672 -.017690; .25 .036646 -.018714; .3 .038753 -.019292;
.35 .040070 -.019456; .4 .040566 -.019145; .45 .040083 -.018183;
.5 .038717 -.016652; .55 .036644 -.014732; .6 .033964 -.012526;
.65 .030758 -.010126; .7 .027098 -.007626; .75 .023046 -.005113;
.8 .018680 -.002720; .85 .014095 -.000613; .9 .009411 .000955;
.95 .004733 .001593; 1 0 0""",
    "64-212": """0 0 0; .005 .011062 -.008519; .0075 .013200 -.010466;
.0125 .016567 -.013309; .025 .022659 -.018070; .05 .031611 -.024598;
.075 .038461 -.029418; .1 .044100 -.033281; .15 .053066 -.039284;
.2 .059788 -.043644; .25 .064743 -.046714; .3 .068140 -.048631;
.35 .070105 -.049478; .4 .070457 -.049049; .45 .068915 -.047030;
.5 .065820 -.043756; .55 .061513 -.039578; .6 .056206 -.034720;
.65 .050074 -.029371; .7 .043272 -.023711; .75 .035954 -.017930;
.8 .028317 -.012270; .85 .020595 -.007045; .9 .013071 -.002662;
.95 .006057 .000284; 1 0 0""",
    "65-218": """0 0 0; .005 .015084 -.011319; .0075 .017832 -.014032;
.0125 .022138 -.017993; .025 .030248 -.024860; .05 .042587 -.034866;
.075 .052216 -.042551; .1 .060282 -.048919; .15 .073162 -.058984;
.2 .082967 -.066541; .25 .090386 -.072170; .3 .095751 -.076131;
.35 .099198 -.078517; .4 .100731 -.079305; .45 .099966 -.078086;
.5 .096754 -.074690; .55 .091104 -.069132; .6 .083502 -.061927;
.65 .074435 -.053592; .7 .064190 -.044451; .75 .053165 -.034943;
.8 .041622 -.025381; .85 .029938 -.016224; .9 .018573 -.008053;
.95 .008185 -.001801; 1 0 0""",
}

_FIVE_MEAN_LINES = {
    1: (0.0580, 361.4),
    2: (0.1260, 51.64),
    3: (0.2025, 15.957),
    4: (0.2900, 6.643),
    5: (0.3910, 3.230),
}

_FIVE_REFLEX_LINES = {
    2: (0.130, 51.99),
    3: (0.217, 15.793),
    4: (0.318, 6.52),
    5: (0.441, 3.191),
}

_SIX_SCALE = {
    3: (0.0, 8.1827699, 1.3776209, -0.092851684, 7.5942563),
    4: (0.0, 4.6535511, 1.038063, -1.5041794, 4.7882784),
    5: (0.0, 6.5718716, 0.49376292, 0.7319794, 1.9491474),
    6: (0.0, 6.7581414, 0.19253769, 0.81282621, 0.85202897),
    7: (0.0, 6.627289, 0.098965859, 0.96759774, 0.90537584),
}


def _six_thickness(family: int, toc: float, x: np.ndarray) -> np.ndarray:
    """Port of PDAS SetSixDigitPoints' conformal mapping, interpolated on x."""
    eps_values, psi_values = TABLES[family]
    sf = np.polynomial.polynomial.polyval(toc, _SIX_SCALE[family])
    phi = np.linspace(0.0, np.pi, 201)
    eps_scaled = sf * np.asarray(eps_values)
    psi_scaled = sf * np.asarray(psi_values)
    z = np.exp(psi_scaled[0] + 1j * phi)
    zprime = z * np.exp(psi_scaled - psi_scaled[0] - 1j * eps_scaled)
    zeta = zprime + 1.0 / zprime
    profile = (zeta[0] - zeta) / abs(zeta[-1] - zeta[0])
    xt = profile.real
    yt = -profile.imag
    return np.interp(x, xt, yt)


def _six_mean_line(cl: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PDAS MeanLine6 with standard a=1, and zero slope at the endpoints."""
    yc = np.zeros_like(x)
    slope = np.zeros_like(x)
    interior = (x > 0.0) & (x < 1.0)
    xx = x[interior]
    omx = 1.0 - xx
    yc[interior] = -cl / (4.0 * np.pi) * (omx * np.log(omx) + xx * np.log(xx))
    slope[interior] = cl / (4.0 * np.pi) * (np.log(omx) - np.log(xx))
    return yc, slope


def _six_surfaces(name: str, points: int) -> tuple[np.ndarray, np.ndarray]:
    family = int(name[1])
    cl = int(name[3]) / 10.0
    thickness = int(name[-2:]) / 100.0
    if thickness <= 0:
        raise ValueError("NACA 6-series thickness must be positive")
    x = (1.0 - np.cos(np.linspace(0.0, np.pi, points))) / 2.0
    yt = _six_thickness(family, thickness, x)
    yc, slope = _six_mean_line(cl, x)
    angle = np.arctan(slope)
    upper = np.column_stack((x - yt * np.sin(angle), yc + yt * np.cos(angle)))
    lower = np.column_stack((x + yt * np.sin(angle), yc - yt * np.cos(angle)))
    return upper, lower


def _four_five_surfaces(name: str, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = (1.0 - np.cos(np.linspace(0.0, np.pi, points))) / 2.0
    thickness = int(name[-2:]) / 100.0
    yt = 5.0 * thickness * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
        + 0.2843 * x**3 - 0.1036 * x**4
    )

    if len(name) == 4:
        camber = int(name[0]) / 100.0
        position = int(name[1]) / 10.0
        if camber == 0:
            yc = np.zeros_like(x)
            slope = np.zeros_like(x)
        else:
            if position == 0:
                raise ValueError("cambered four-digit NACA requires a nonzero camber position")
            yc = np.where(
                x < position,
                camber / position**2 * (2 * position * x - x**2),
                camber / (1 - position) ** 2 * ((1 - 2 * position) + 2 * position * x - x**2),
            )
            slope = np.where(
                x < position,
                2 * camber / position**2 * (position - x),
                2 * camber / (1 - position) ** 2 * (position - x),
            )
    else:
        line = int(name[1])
        if name[2] == "0" and line in _FIVE_MEAN_LINES:
            r, k1 = _FIVE_MEAN_LINES[line]
            k1 *= int(name[0]) / 2.0
            yc = np.where(
                x < r,
                k1 / 6.0 * (x**3 - 3 * r * x**2 + r**2 * (3 - r) * x),
                k1 / 6.0 * r**3 * (1 - x),
            )
            slope = np.where(
                x < r,
                k1 / 6.0 * (3 * x**2 - 6 * r * x + r**2 * (3 - r)),
                -k1 / 6.0 * r**3,
            )
        elif name[2] == "1" and line in _FIVE_REFLEX_LINES:
            r, k1 = _FIVE_REFLEX_LINES[line]
            xmax = line / 20.0
            k21 = (3.0 * (r - xmax) ** 2 - r**3) / (1.0 - r) ** 3
            aft = (1.0 - r) ** 3
            common = -k21 * aft * x - x * r**3 + r**3
            yc = np.where(x < r, (x-r)**3, k21 * (x-r)**3) + common
            slope = np.where(x < r, 3.0 * (x-r)**2, 3.0 * k21 * (x-r)**2)
            slope -= k21 * aft + r**3
            factor = k1 * (0.15 * int(name[0])) / 1.8
            yc *= factor
            slope *= factor
        else:
            raise ValueError("unsupported five-digit NACA mean line")

    angle = np.arctan(slope)
    upper = np.column_stack((x - yt * np.sin(angle), yc + yt * np.cos(angle)))
    lower = np.column_stack((x + yt * np.sin(angle), yc - yt * np.cos(angle)))
    return x, upper, lower


def naca_polygon(designation: str, chord: float, points: int = 160) -> np.ndarray:
    """Return a CCW closed section polygon, leading edge at x=0 and chord in metres.

    Supports conventional four-digit sections, five-digit sections with
    210–250 non-reflex or 221–251 reflex mean lines, and conventional
    63–67 sections with a=1 mean lines.
    """
    if not np.isfinite(chord) or chord <= 0:
        raise ValueError("chord must be finite and positive")
    if points < 16:
        raise ValueError("points must be at least 16 per surface")
    name = re.sub(r"^NACA\s*", "", designation.strip().upper())
    if re.fullmatch(r"\d{4,5}", name):
        _, upper, lower = _four_five_surfaces(name, points)
    elif name in _SIX_SERIES:
        rows = np.array([[float(v) for v in row.split()] for row in _SIX_SERIES[name].split(";")])
        x = (1.0 - np.cos(np.linspace(0.0, np.pi, points))) / 2.0
        upper = np.column_stack((x, np.interp(x, rows[:, 0], rows[:, 1])))
        lower = np.column_stack((x, np.interp(x, rows[:, 0], rows[:, 2])))
    elif re.fullmatch(r"6[3-7]-\d\d{2}", name):
        upper, lower = _six_surfaces(name, points)
    else:
        raise ValueError(f"unsupported NACA designation: {designation!r}")

    # The upper surface runs from trailing to leading edge, then lower back to trailing.
    polygon = np.vstack((upper[::-1], lower[1:]))
    return polygon * chord
