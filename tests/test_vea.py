# -*- coding: utf-8 -*-
""" Visco-elastic analysis (NSFopen.process.vea): the sweep configuration, the steps, the lock-in, and the moduli of a
Kelvin-Voigt sample (E* = E0 + i w eta) indented by a sphere and modulated by the piezo, with and without the drag of
a calibration sweep. Also the .nhf deflection unit (read in V, so the force is right). """

import json
import math
import pathlib

import numpy as np
import pytest

from NSFopen.process import spectroscopy as sp
from NSFopen.process import vea

K, SENS, R, NU = 0.15, 1e-7, 1e-6, 0.5          # N/m, m/V, m
E0, ETA = 2000.0, 3.0                            # Pa (reduced), Pa s
DEPTH, AMPLITUDE = 400e-9, 40e-9                 # m: the mean indentation and the piezo modulation
FREQUENCIES = (10.0, 100.0, 7)                   # logarithmic, downwards


def _config(output_id=0, direction=1, points=FREQUENCIES[2]):
    p = {"output_id": output_id, "start_frequency": FREQUENCIES[0], "end_frequency": FREQUENCIES[1],
         "frequency_datapoints": points, "sweep_type": 1, "sweep_direction": direction, "sines_number": 10,
         "modulation_amplitude": AMPLITUDE}
    return json.dumps({"property": {k: {"value": str(v)} for k, v in p.items()}})


def _sweep(drag=0.0, contact=True, rate=40):
    """ (time, Z, deflection in V, meta) of a sweep: 10 periods of rate samples per frequency, a marker sample at
        the end. Z falls towards the sample; the sample (contact) is a Kelvin-Voigt Hertz contact at DEPTH, the
        cantilever also feels a drag force -drag * dZ/dt (calibration: no contact). """
    frequencies = vea.SweepConfig.from_json(_config()).frequencies()
    stiffness_per_e = 2.0 * math.sqrt(R * DEPTH)                     # dg/dh of the sphere at DEPTH
    t_all, z_all, d_all, m_all, t0 = [], [], [], [], 0.0
    for i, f in enumerate(frequencies):
        w = 2 * math.pi * f
        t = t0 + np.arange(10 * rate) / (rate * f)
        s = (E0 + 1j * w * ETA) * stiffness_per_e if contact else 0.0   # complex contact stiffness
        # x = -Z towards the sample, x = A sin(wt); the tip: delta = x - F/k, F = s delta + drag on x
        x_hat = AMPLITUDE
        delta_hat = x_hat / (1.0 + s / K) if contact else 0.0
        force_hat = s * delta_hat + 1j * w * drag * x_hat
        phase = w * (t - t0)
        static_force = E0 * (4 / 3) * math.sqrt(R) * DEPTH ** 1.5 if contact else 0.0
        force = static_force + np.imag(force_hat * np.exp(1j * phase))  # A sin(wt + phi) = Im(A e^{i phi} e^{iwt})
        x = (DEPTH + static_force / K if contact else -1e-6) + np.imag(x_hat * np.exp(1j * phase))
        t_all.append(t), z_all.append(-x), d_all.append(force / K / SENS), m_all.append(np.full(t.size, i % 2 + 1))
        t0 = t[-1] + 1 / (rate * f)
    t_all.append([t0]), z_all.append([z_all[-1][-1]]), d_all.append([d_all[-1][-1]]), m_all.append([7])
    return [np.concatenate(v) for v in (t_all, z_all, d_all, m_all)]


def _approach():
    z = np.linspace(-2e-6, 800e-9, 400)                              # x towards the sample; contact at 0
    force = E0 * (4 / 3) * math.sqrt(R) * np.clip(z, 0, None) ** 1.5
    for _ in range(60):                                              # tip position: delta = x - F/k
        force = E0 * (4 / 3) * math.sqrt(R) * np.clip(z - force / K, 0, None) ** 1.5
    keep = z - force / K <= DEPTH * 1.05
    return -z[keep], force[keep] / K / SENS


def _file(name, drag=0.0, contact=True, output_id=0):
    t, z, d, meta = _sweep(drag, contact)
    segments = {"VEA Sweep 1": {"Position Z": [z], "Deflection": [d], "Time": [t], vea.META_CHANNEL: [meta]}}
    if contact:
        az, ad = _approach()
        segments = {"Advance to Setpoint 1": {"Position Z": [az], "Deflection": [ad], "Time": [np.arange(az.size)]},
                    **segments,
                    "Retract 1": {"Position Z": [az[::-1]], "Deflection": [ad[::-1]], "Time": [np.arange(az.size)]}}
    spec = sp.SpecFile.from_curves(name, segments, {"Position Z": "m", "Deflection": "V", "Time": "s"},
                                   spring_constant=K, sensitivity=SENS)
    spec._segment_attributes = {"VEA Sweep 1": {"segment_configuration": _config(output_id)}}
    return spec


def test_configuration_and_steps():
    config = vea.SweepConfig.from_json(_config())
    np.testing.assert_allclose(config.frequencies(), np.geomspace(100, 10, 7))
    assert config.mode == "Piezo-Modulation" and config.amplitude == AMPLITUDE
    assert vea.SweepConfig.from_json(_config(direction=0)).frequencies()[0] == pytest.approx(10.0)
    meta = np.array([0, 0, 1, 1, 1, 2, 2, 2, 9])                     # a block before, two steps, a marker
    np.testing.assert_array_equal(vea.step_offsets(meta, 2), [2, 5, 8])
    with pytest.raises(vea.VEAError):
        vea.step_offsets(meta, 5)
    with pytest.raises(vea.VEAError):
        vea.SweepConfig.from_json("{}")


def test_lock_in():
    t = np.arange(400) / 4000.0
    signal = 3.0 * np.sin(2 * np.pi * 50 * t + 0.7) + 1.5
    amplitude, mean = vea.demodulate(signal[None, :], t, np.array([0, 400]), np.array([50.0]), portion=0.5)
    assert abs(amplitude[0, 0]) == pytest.approx(3.0) and np.angle(amplitude[0, 0]) == pytest.approx(0.7)
    assert mean[0, 0] == pytest.approx(1.5)


def test_kelvin_voigt_moduli():
    spec = _file("kv.nhf")
    analysis = sp.ForceAnalysis(spec, sp.ForceSettings(model="hertz", shape="sphere", radius=R, poisson=NU,
                                                       baseline="none"))
    result = vea.VEAAnalysis(analysis).analyze(0)
    assert result.error == ""
    w = 2 * np.pi * result.frequencies
    reduced = 1 - NU ** 2
    np.testing.assert_allclose(result.storage, reduced * E0, rtol=0.03)
    np.testing.assert_allclose(result.loss, reduced * w * ETA, rtol=0.03)
    np.testing.assert_allclose(result.tangent, w * ETA / E0, rtol=0.04)
    np.testing.assert_allclose(result.indentation, DEPTH, rtol=0.03)
    assert result.static.modulus == pytest.approx(reduced * E0, rel=0.03)


def test_drag_from_the_calibration():
    drag = 2e-6                                                      # N s/m: as large as the sample's loss
    sample = _file("drag.nhf", drag=drag)
    free = _file("free.nhf", drag=drag, contact=False)
    analysis = sp.ForceAnalysis(sample, sp.ForceSettings(model="hertz", shape="sphere", radius=R, poisson=NU,
                                                         baseline="none"))
    v = vea.VEAAnalysis(analysis)
    w = 2 * np.pi * v.config.frequencies()
    plain = v.analyze(0)
    assert np.all(plain.loss > (1 - NU ** 2) * w * ETA * 1.2)          # the drag looks like loss
    v.load_calibration(free)
    corrected = v.analyze(0)
    np.testing.assert_allclose(corrected.loss, (1 - NU ** 2) * w * ETA, rtol=0.05)
    np.testing.assert_allclose(corrected.storage, (1 - NU ** 2) * E0, rtol=0.05)


def test_cleandrive_needs_a_calibration():
    spec = _file("cd.nhf", output_id=1)
    analysis = sp.ForceAnalysis(spec, sp.ForceSettings(model="hertz", shape="sphere", radius=R))
    assert "calibration" in vea.VEAAnalysis(analysis).analyze(0).error


def test_jkr_contact_radius():
    a = vea.jkr_contact_radius(np.array([400e-9, -1.0]), R, 3000.0, 0.0)
    assert a[0] == pytest.approx(math.sqrt(R * 400e-9), rel=1e-3) and np.isnan(a[1])
    w, e = 1e-3, 3000.0
    radius = vea.jkr_contact_radius(np.array([100e-9]), R, e, w)[0]
    assert radius ** 2 / R - math.sqrt(2 * math.pi * w * radius / e) == pytest.approx(100e-9, rel=1e-3)


def test_nhf_deflection_is_read_in_volt():
    """ The force of an .nhf curve: the deflection is read in V (the unit the file reports), not in N. """
    path = pathlib.Path(sp.__file__).parent.parent / "read" / "spec_test.nhf"
    if not path.exists():
        pytest.skip("spec_test.nhf is not in this installation")
    spec = sp.SpecFile(path)
    assert spec.unit(spec.segments[0].name, "Deflection") == "V"
    curve = sp.ForceAnalysis(spec).curve(0, fit=False)
    assert 1e-11 < curve.values["max force"][0] < 1e-6                 # nN, not 1e-17 N


def test_model_fit_and_crossover():
    """ The power law with a viscous term fitted to a sweep, and the crossover E' = E''. """
    f = np.geomspace(1, 1000, 20)
    w = 2 * np.pi * f
    data = 500 * (1j * w * vea.REFERENCE_TIME) ** 0.2 + 1j * w * 0.8
    fit = vea.fit_model(f, data)
    assert (fit.e0, fit.beta, fit.mu) == pytest.approx((500, 0.2, 0.8), rel=1e-4)
    assert fit.r2 == pytest.approx(1.0) and not fit.extrapolated
    assert vea.measured_crossover(f, data.imag / data.real) == pytest.approx(fit.crossover, rel=0.02)
    np.testing.assert_allclose(fit.modulus([fit.crossover]).real, fit.modulus([fit.crossover]).imag, rtol=1e-9)
    assert fit.relaxation_time == pytest.approx(1 / (2 * np.pi * fit.crossover))
    # the plain power law: tan(delta) = tan(pi beta / 2) at every frequency, no crossover below beta 0.5
    plain = vea.fit_model(f, 300 * (1j * w) ** 0.3, "power")
    assert plain.beta == pytest.approx(0.3, abs=1e-4) and plain.mu == 0 and np.isnan(plain.crossover)
    # a sweep that ends before the crossover: it is extrapolated
    short = vea.fit_model(f[:8], data[:8])
    assert short.extrapolated and short.crossover == pytest.approx(fit.crossover, rel=1e-3)
    assert np.isnan(vea.measured_crossover(f[:8], (data.imag / data.real)[:8]))
    with pytest.raises(vea.VEAError):
        vea.fit_model(f[:2], data[:2])


def test_kelvin_voigt_is_beta_zero_plus_viscosity():
    """ A Kelvin-Voigt solid, E* = E0 + i w eta, is the model with beta = 0 and mu = eta. """
    spec = _file("kv.nhf")
    analysis = sp.ForceAnalysis(spec, sp.ForceSettings(model="hertz", shape="sphere", radius=R, poisson=NU,
                                                       baseline="none"))
    result = vea.VEAAnalysis(analysis).analyze(0)
    reduced = 1 - NU ** 2
    assert result.fit.beta == pytest.approx(0.0, abs=0.01)
    assert result.fit.e0 == pytest.approx(reduced * E0, rel=0.03)
    assert result.fit.mu == pytest.approx(reduced * ETA, rel=0.03)
    assert result.fit.crossover == pytest.approx(E0 / ETA / (2 * np.pi), rel=0.04)     # 106 Hz, just above the sweep
    assert result.fit.extrapolated
    none = vea.VEAAnalysis(analysis, settings=vea.VEASettings(model="none")).analyze(0)
    assert none.fit is None
