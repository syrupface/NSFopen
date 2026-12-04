# -*- coding: utf-8 -*-
""" WaveMode NMA images read as force curves (NSFopen.process.spectroscopy.SpecFile): the cut of each wave period into
approach and retract, the image (line by line) order of the curves, and a Hertz contact fitted through the whole
chain (free wave as Z, interaction as deflection). Files are written here with the layout of Studio files. """

import math
import os
import tempfile

import numpy as np
import pytest
from scipy.optimize import brentq

from NSFopen.process import spectroscopy as sp
from test_nsfopen import _channel, _nma_file, _root

SENS, K = 2e-8, 0.5                                   # m/V and N/m of the files written here


@pytest.fixture
def folder():
    with tempfile.TemporaryDirectory() as name:
        yield name


def test_nma_file_as_curves(folder):
    path = os.path.join(folder, "n.nhf")
    _nma_file(path)                                       # 3 x 2 pixels, pixel n: interaction (n + 1) * 0.02 V
    assert sp.is_spectroscopy_file(path) and sp.is_nma_file(path)
    spec = sp.SpecFile(path)
    assert (spec.n_curves, spec.grid, spec.snake, spec.nma_scan) == (6, (3, 2), False, "Forward")
    assert [(s.name, s.kind) for s in spec.segments] == [("Approach", sp.APPROACH), ("Retract", sp.RETRACT)]
    assert spec.default_channels() == (sp.NMA_Z, sp.NMA_INTERACTION, "force")
    approach = spec.data("Approach", sp.NMA_Z, 0)
    retract = spec.data("Retract", sp.NMA_Z, 0)
    assert approach.size + retract.size == 20 and approach.size == 10          # cut at the closest approach
    assert approach[0] > approach[-1] and retract[0] < retract[-1]             # Z falls to the sample and back
    np.testing.assert_allclose(spec.data("Retract", sp.NMA_INTERACTION, 5), 0.12, atol=2e-3)
    np.testing.assert_allclose(np.diff(spec.data("Approach", sp.NMA_TIME, 0)), 1 / 2e5)
    # line by line: pixel 4 is line 1, column 1; the positions are the pixel centers of a 1 um image
    assert spec.cell(4) == (1, 1) and spec.index(1, 2) == 5
    np.testing.assert_allclose(spec.positions[[0, 2, 3]], [[1 / 6e6, 0.25e-6], [5 / 6e6, 0.25e-6], [1 / 6e6, 0.75e-6]])
    view = sp.map_view(spec, range(6))
    np.testing.assert_array_equal(view.to_map(np.arange(6.0)), [[0, 1, 2], [3, 4, 5]])
    assert sp.subset(spec, 1, (1, 1, 0, 2)) == [3, 4, 5]
    # the scans of the file, and a part of the file for the worker processes
    backward = sp.SpecFile(path, scan="Backward")
    assert backward.nma_scan == "Backward" and "WaveMode NMA" in backward.info
    part = spec.subset([4, 5], ["Approach", "Retract"], [sp.NMA_Z, sp.NMA_INTERACTION])
    np.testing.assert_array_equal(part.data("Retract", sp.NMA_INTERACTION, 4), spec.data("Retract", sp.NMA_INTERACTION, 4))
    assert part.nma is None and part.cell(4) == (1, 1)


def _hertz_nma_file(path, modulus, radius=10e-9, poisson=0.5, nx=4, ny=3, samples=200, amplitude=20e-9):
    """ A WaveMode NMA image of a sample that the tip touches near the bottom of the wave: the free wave is a cosine
        of the given amplitude (m), the sample surface lies 15 nm below its center, and the interaction follows from
        the balance of the cantilever (k * interaction) and a Hertz contact. Pixel n is 0.2 nm higher than pixel n-1. """
    phase = 2 * np.pi * np.arange(samples) / samples
    wave_m = amplitude * np.cos(phase)                      # free wave in m; minimum (closest) in the middle
    reduced = modulus / (1 - poisson ** 2)
    interaction = np.zeros((nx * ny, samples))
    for n in range(nx * ny):
        surface = -15e-9 + n * 0.2e-9                     # Z of the surface; the tip is at Z + interaction (m)
        for i, z in enumerate(wave_m):
            pressing = surface - z                          # > 0: the free tip would be inside the sample
            if pressing <= 0:
                continue
            # tip pushed up by d (m): k d = 4/3 E* sqrt(R) (pressing - d)^1.5
            d = brentq(lambda d: K * d - 4 / 3 * reduced * math.sqrt(radius) * (pressing - d) ** 1.5, 0.0, pressing)
            interaction[n, i] = d
    with _root(path) as f:
        g = f.create_group("group_0000")
        g.attrs.update({"group_type": "wavemode_nma", "measurement_name": "NMA", "rect_axis_range": [1e-6, 1e-6],
                        "scan_direction": "up", "spm_probe_calibration_deflection_sensitivity": SENS,
                        "spm_probe_calibration_spring_constant": K, "wavemode_frequency": 2e4})
        low, high = -5.0, 5.0
        scale = (2.0 ** 15 - 1) / high
        to_raw = lambda volts: np.round(np.asarray(volts) * scale).astype(np.int16)      # noqa: E731
        _channel(g, "dataset_0000", "WaveMode Free Wave", to_raw(wave_m / SENS), low, high, "volt (V)", np.int16)
        _channel(g, "dataset_0001", "WaveMode Free Wave Baseline", to_raw([0.0]), low, high, "volt (V)", np.int16)
        s = g.create_group("subgroup_0000")
        s.attrs.update({"segment_name": "Forward", "rect_axis_size": [ny, nx]})
        _channel(s, "dataset_0000", "Topography", np.zeros(nx * ny, np.int32))
        _channel(s, "dataset_0002", "NMA Deflection Baseline", to_raw(np.zeros(nx * ny)), low, high, "volt (V)",
                 np.int16)
        fast = (wave_m[None, :] + interaction) / SENS
        _channel(s, "dataset_0001", "Fast In Deflection (16bit)", to_raw(fast.ravel()), low, high, "volt (V)",
                 np.int16)


def test_hertz_through_the_nma_chain(folder):
    path = os.path.join(folder, "h.nhf")
    _hertz_nma_file(path, 50e6)
    spec = sp.SpecFile(path)
    settings = sp.ForceSettings(model="hertz", shape="sphere", radius=10e-9, poisson=0.5, baseline="offset",
                                retract_baseline="approach")
    analysis = sp.ForceAnalysis(spec, settings)
    curve = analysis.curve(5)
    assert analysis._sign == -1.0                           # the file says that Z falls towards the sample
    assert curve.fit is not None and curve.fit.success
    assert curve.fit.modulus == pytest.approx(50e6, rel=0.05)
    assert curve.values["max force"][0] > 0                 # repulsive > 0
    # the scanner stands still within a period: no heights from the curves; the pull-off distance is the tip's
    assert not any(name in curve.values for name in sp.PIEZO_HEIGHTS)
    assert "pull-off distance" in curve.values and not spec.x_is_piezo
    thin = sp.ForceAnalysis(spec, sp.ForceSettings(model="hertz", thickness_mode="map")).curve(5)
    assert "WaveMode NMA" in thin.error and thin.fit is None
    results = analysis.run(workers=1)
    modulus = results.map("E")
    assert modulus.shape == (3, 4) and np.nanmedian(modulus) == pytest.approx(50e6, rel=0.05)
    # the fitted contact point follows the surface, 0.2 nm higher per pixel, line by line (the sign: x points to
    # the sample, so a higher surface is touched at a smaller x)
    contact = results.map("contact point")
    np.testing.assert_allclose(np.diff(contact.ravel()), -0.2e-9, atol=0.03e-9)


def test_retract_baseline_from_the_approach():
    """ A retract whose far end still holds adhesion: its own baseline shifts the adhesion, the approach's does not. """
    x = np.linspace(0, 1e-8, 50)
    approach = np.where(x > 8e-9, (x - 8e-9) * 10, 0.0)
    retract = np.where(x > 8e-9, (x - 8e-9) * 10, -2e-9 * (x / 8e-9))      # pulls up to the far end
    spec = sp.SpecFile.from_curves("t", {"Approach": {"z": [x], "Deflection": [approach]},
                                         "Retract": {"z": [x[::-1]], "Deflection": [retract[::-1]]}},
                                   {"z": "m", "Deflection": "N"}, spring_constant=1.0)
    own = sp.ForceAnalysis(spec, sp.ForceSettings(baseline="offset", baseline_to=40)).curve(0, fit=False)
    shared = sp.ForceAnalysis(spec, sp.ForceSettings(baseline="offset", baseline_to=40,
                                                     retract_baseline="approach")).curve(0, fit=False)
    assert shared.values["adhesion (minimum retract)"][0] == pytest.approx(2e-9 * x[x <= 8e-9].max() / 8e-9, rel=1e-6)
    assert own.values["adhesion (minimum retract)"][0] < shared.values["adhesion (minimum retract)"][0]


def test_rise_start_ignores_ringing_before_the_contact():
    """ Ringing before the contact that goes above 20 % of the maximum (the approach ringing not taken out) does not
        move the contact back to the start of the approach. """
    t = np.arange(120)
    ring = 2.5 * np.sin(2 * np.pi * t / 7.0) * np.exp(-t / 200.0)           # 25 % of the maximum
    rise = np.clip(t - 70, 0, None) ** 1.5
    force = np.where(t < 70, ring, rise * 10.0 / rise.max())
    j = sp.rise_start(force)
    assert 66 <= j <= 70                                                     # the last trough before the rise
    flat = np.concatenate([np.zeros(50), np.linspace(0, 10, 30)])
    assert sp.rise_start(flat) == 50                                         # a flat baseline: its last point
