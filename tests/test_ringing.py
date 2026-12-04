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


def test_first_dip_is_the_pull_off():
    """ The adhesion minimum is the first attractive dip after the contact, not a later ringing trough. """
    t = np.arange(0, 30e-6, 1 / RATE)
    contact = np.where(t < 3e-6, 10e-9 * (3e-6 - t) / 3e-6, 0.0)
    dip = np.where((t >= 3e-6) & (t < 4e-6), -1.0e-9 * np.sin(np.pi * (t - 3e-6) / 1e-6), 0.0)
    ring = np.where(t >= 4e-6, 2e-9 * np.sin(2 * np.pi * FREQ * (t - 4e-6)) * np.exp(-(t - 4e-6) / 40e-6), 0.0)
    force = contact + dip + ring                       # the ringing (2 nN) is deeper than the pull-off (1 nN)
    low = sp.first_dip(force, 10e-9)
    assert 3e-6 <= t[low] < 4e-6 and force[low] == pytest.approx(-1e-9, rel=0.15)   # 3 samples in the dip
    assert force.min() < force[low]                     # the plain minimum would be a ringing trough
    # a sticky contact: a deep slow dip, small ringing after it; and noise at zero does not end the dip
    sticky = np.where(t < 3e-6, 10e-9 * (3e-6 - t) / 3e-6, -20e-9 * np.sin(np.pi * np.clip(t - 3e-6, 0, 6e-6) / 12e-6))
    sticky = np.where(t >= 9e-6, 0.5e-9 * np.sin(2 * np.pi * FREQ * (t - 9e-6)), sticky)
    sticky[9] = 0.05e-9                                  # a flicker back above zero on the way down
    assert sp.first_dip(sticky, 10e-9) == int(np.argmin(sticky))
    assert sp.first_dip(np.array([3.0, 2.0, 1.0]), 3.0) == 2          # no attraction at all: the lowest point


def test_ringing_taken_out_of_the_next_approach():
    """ A periodic ramp: the ringing after the pull-off goes on into the approach of the next period (the same
        curve, one period later). It is fitted on the retract and taken out of the approach up to the contact. """
    period = 50e-6
    t, x, force, _ = _retract(end=25e-6)
    tau = Q / (math.pi * FREQ)
    t_a = np.arange(0, 25e-6, 1 / RATE)                               # the approach of the period, time from 0
    x_a = 100e-9 - SPEED * (25e-6 - t_a)                               # towards the sample
    since = t_a + period - (25e-6 + 7.5e-6)                            # time since the release in the retract
    ring = -F_RESTORED * np.exp(-since / tau) * np.cos(2 * np.pi * FREQ * since)
    contact = np.clip((t_a - 20e-6) / 5e-6, 0, None) * 10e-9           # touches at 20 us
    approach = contact + np.where(t_a < 20e-6, ring, 0.0)
    # the retract lasts the rest of the period: its ringing goes on to 50 us
    t_r = np.arange(0, period - 25e-6, 1 / RATE)
    _, x_r, f_r, _ = _retract(end=t_r[-1] + 1 / RATE)
    spec = sp.SpecFile.from_curves("periodic", {
        "Approach": {"Z": [x_a], "Deflection": [approach / K], "Time": [t_a]},
        "Retract": {"Z": [x_r], "Deflection": [f_r / K], "Time": [t_r + 25e-6]}},
        {"Z": "m", "Deflection": "m", "Time": "s"}, spring_constant=K)
    spec.period = period
    settings = dict(baseline="offset", retract_baseline="approach", ringing=True)
    plain = sp.ForceAnalysis(spec, sp.ForceSettings(**settings)).curve(0, fit=False)
    clean = sp.ForceAnalysis(spec, sp.ForceSettings(approach_ringing=True, **settings)).curve(0, fit=False)
    free = t_a < 19e-6
    assert np.std(plain.approach.force[free]) > 0.2 * F_RESTORED * math.exp(-period / 2 / tau)
    assert np.std(clean.approach.force[free]) < 0.15 * np.std(plain.approach.force[free])
    np.testing.assert_allclose(clean.approach.force + clean.approach_ringing - plain.approach.force, 0,
                               atol=0.02 * F_RESTORED)                  # only the ringing was taken out
    assert clean.values["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.05)
    assert sp.rise_start(clean.approach.force) == pytest.approx(int(20e-6 * RATE), abs=1)


def test_snap_gradual_and_still_attached():
    """ Release types: the tip lets go within a ringing cycle of the pull-off (snap), a neck that holds on longer
        (gradual), or the force has not come back to zero at the end (still attached). """
    t, x, force, delta = _retract()                                    # 1.5 us from D to E: 0.65 ringing cycles
    snap = ringing.analyze(t, x, force, delta, K)
    assert snap["release"][0] == 0 and snap["release time"][0] == pytest.approx(1.5e-6, abs=1 / RATE)
    t, x, force, delta = _retract(t_e=30e-6, end=60e-6)
    slow = ringing.analyze(t, x, force, delta, K)
    assert slow["release"][0] == 1 and slow["release time"][0] == pytest.approx(24e-6, abs=1 / RATE)
    assert slow["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.03)
    # the neck still pulls at the end of the retract: no ringing, but the residual force and neck height
    t, x, force, delta = _retract(t_e=50e-6, end=40e-6)
    with pytest.raises(ringing.StillAttached, match="still pulls") as info:
        ringing.analyze(t, x, force, delta, K)
    values = info.value.values
    tail = int(math.ceil(0.1 * (t.size - np.argmin(force))))
    assert values["release"][0] == 2 and values["residual force"][0] == pytest.approx(-force[-tail:].mean())
    assert values["pull-off neck height"][0] == pytest.approx(_expected()["pull-off neck height"], rel=0.06)
    assert "restored adhesion" not in values


def test_release_found_in_the_next_period():
    """ A periodic ramp: the tip lets go after the end of the retract, in the free start of the next period (the
        tail). The search goes on there, and the disconnection uses the tail's position. """
    t, x, force, delta = _retract(t_e=12e-6, end=40e-6)
    cut = t < 10e-6
    tail = ~cut
    detail = {}
    values = ringing.analyze(t[cut], x[cut], force[cut], delta[cut], K, t[tail], force[tail], detail=detail,
                             tail_x=x[tail])
    assert values["release"][0] == 1 and values["release time"][0] == pytest.approx(6e-6, abs=1 / RATE)
    assert values["restored adhesion"][0] == pytest.approx(F_RESTORED, rel=0.03)
    assert values["disconnection distance"][0] == pytest.approx(_expected(t_e=12e-6)["disconnection distance"],
                                                                rel=0.03)
    assert values["residual force"][0] > 0                               # still pulling at the end of the retract
    assert detail["release"] == 1
