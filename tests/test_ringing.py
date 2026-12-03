# -*- coding: utf-8 -*-
""" Ringing Mode analysis (NSFopen.process.ringing): a retract with a known pull-off, a slow neck release and free
ringing after the disconnection; the values against the numbers that built it, alone and through ForceAnalysis. """

import math

import numpy as np
import pytest

from NSFopen.process import ringing
from NSFopen.process import spectroscopy as sp

K = 2.0                                     # N/m
F_ADHESION, F_RESTORED = 10e-9, 3e-9        # N: the pull-off and the force at the disconnection
FREQ, Q = 430e3, 40.0
RATE = 3e6                                  # samples per s
SPEED = 2e-3                                # m/s of the piezo away from the sample


def _retract(t_b=3e-6, t_d=6e-6, t_e=7.5e-6, end=40e-6, restored=F_RESTORED):
    """ (t, x, force, delta): repulsive until t_b, pulled down to -F_ADHESION at t_d, the neck yields to -F_RESTORED
        at t_e, then the free ringing that starts from -F_RESTORED. x towards the sample, falling. """
    t = np.arange(0, end, 1 / RATE)
    force = np.where(t < t_b, 5e-9 * (t_b - t) / t_b, -F_ADHESION * (t - t_b) / (t_d - t_b))
    force = np.where(t >= t_d, -F_ADHESION + (F_ADHESION - restored) * (t - t_d) / (t_e - t_d), force)
    tau = Q / (math.pi * FREQ)
    free = -restored * np.exp(-(t - t_e) / tau) * np.cos(2 * np.pi * FREQ * (t - t_e))
    force = np.where(t >= t_e, free, force)
    x = 100e-9 - SPEED * t
    return t, x, force, x - force / K


def _expected(t_b=3e-6, t_d=6e-6, t_e=7.5e-6):
    delta = lambda t, f: 100e-9 - SPEED * t - f / K                       # noqa: E731
    return {"pull-off neck height": delta(t_b, 0.0) - delta(t_d, -F_ADHESION),
            "disconnection distance": delta(t_b, 0.0) - delta(t_e, -F_RESTORED),
            "disconnection energy loss": (F_ADHESION ** 2 - F_RESTORED ** 2) / (2 * K)}


def test_values_of_a_known_retract():
    t, x, force, delta = _retract()
    detail = {}
    values = ringing.analyze(t, x, force, delta, K, detail=detail)
    assert values["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.03)
    assert values["ringing frequency"][0] == pytest.approx(FREQ, rel=0.002)
    assert values["ringing Q"][0] == pytest.approx(Q, rel=0.05)
    assert values["ringing fit R²"][0] > 0.999
    for name, value in _expected().items():
        assert values[name][0] == pytest.approx(value, rel=0.06), name
    assert values["adhesion height"][0] == pytest.approx(-(100e-9 - SPEED * 6e-6), abs=1e-9)
    assert detail["t_disconnection"] == pytest.approx(7.5e-6, abs=1 / RATE)
    wave, envelope = ringing.ringing_model(detail, t[t >= detail["t1"]])
    np.testing.assert_allclose(wave, force[t >= detail["t1"]], atol=0.01 * F_RESTORED)
    assert np.all(envelope <= wave + 1e-15)


def test_fixed_frequency_and_q_and_a_sharp_release():
    t, x, force, delta = _retract()
    fixed = ringing.analyze(t, x, force, delta, K, f0=FREQ, q=Q)
    assert fixed["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.03)
    assert fixed["ringing Q"][0] == pytest.approx(Q)
    # a brittle contact: the ringing starts at the pull-off, restored adhesion = adhesion, no energy lost
    t, x, force, delta = _retract(t_e=6e-6 + 1e-12, restored=F_ADHESION)
    sharp = ringing.analyze(t, x, force, delta, K)
    assert sharp["restored adhesion"][0] == pytest.approx(F_ADHESION, rel=0.05)
    assert sharp["disconnection energy loss"][0] == pytest.approx(0.0, abs=0.1 * F_ADHESION ** 2 / K)


def test_no_ringing_to_find():
    t, x, force, delta = _retract()
    with pytest.raises(ringing.RingingError):
        ringing.analyze(t, x, np.abs(force), delta, K)                    # never pulls on the tip
    calm = np.where(t > 7.5e-6, 0.0, force)
    calm[t > 7.5e-6] = -1e-12                                           # does not come back to zero
    with pytest.raises(ringing.RingingError):
        ringing.analyze(t, x, calm, delta, K)
    with pytest.raises(ringing.RingingError, match="too fast"):
        ringing.analyze(t, x, force, delta, K, f0=RATE / 2)


def test_through_force_analysis():
    t, x, force, _ = _retract()
    approach_x = x[::-1]                                                 # far -> near, a contact at the end
    approach_force = np.clip((approach_x - 95e-9) * 1.0, 0, None)
    spec = sp.SpecFile.from_curves("ringing", {
        "Approach": {"Z": [approach_x], "Deflection": [approach_force / K], "Time": [t - t[-1] - 1e-6]},
        "Retract": {"Z": [x], "Deflection": [force / K], "Time": [t]}},
        {"Z": "m", "Deflection": "m", "Time": "s"}, spring_constant=K)
    plain = sp.ForceAnalysis(spec, sp.ForceSettings(baseline="none")).curve(0, fit=False)
    assert "restored adhesion" not in plain.values
    curve = sp.ForceAnalysis(spec, sp.ForceSettings(baseline="none", ringing=True)).curve(0, fit=False)
    assert curve.ringing_error == ""
    assert curve.values["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.03)
    assert curve.ringing["t_adhesion"] == pytest.approx(6e-6, abs=1 / RATE)
    no_time = sp.SpecFile.from_curves("t", {"Approach": {"Z": [approach_x], "Deflection": [approach_force / K]},
                                            "Retract": {"Z": [x], "Deflection": [force / K]}},
                                      {"Z": "m", "Deflection": "m"}, spring_constant=K)
    curve = sp.ForceAnalysis(no_time, sp.ForceSettings(baseline="none", ringing=True)).curve(0, fit=False)
    assert "no time" in curve.ringing_error and "restored adhesion" not in curve.values
