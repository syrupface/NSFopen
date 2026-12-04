# -*- coding: utf-8 -*-
"""
Visco-elastic analysis (VEA, Nanosurf's name for AFM-DMA) of force spectroscopy with a frequency sweep.

At every spec point the tip indents the sample (Advance to Setpoint), may wait, and then a small sine modulation is
swept over frequencies (VEA Sweep) before the retract. For every frequency the deflection and the indentation are
demodulated; their ratio is the dynamic contact stiffness, which with the geometry of the contact gives the storage and
loss modulus E', E'' and the loss tangent tan(delta) = E''/E'. The method follows Nanosurf's Ana2: lock-in detection by
linear least squares, the step structure from the sampler meta channel, an optional reference channel and Z delay,
and a calibration sweep of the free cantilever (hydrodynamic drag for Piezo modulation, the reference for CleanDrive).

Modulation types (segment configuration, output_id):
  0 Piezo-Modulation        response r = D/I, with a calibration  r = D/I - Dr/Ir (drag of the cantilever)
  1 CleanDrive Modulation   r = Dr/D - 1 (free cantilever over the cantilever in contact; needs a calibration)
  2 Force-Modulation        r = D/I
with D, I the complex amplitudes of deflection and indentation, Dr, Ir those of the calibration.

Moduli: the contact stiffness is S = k r; with the reduced modulus E* of the contact model, S = E* g'(d0) at the mean
indentation d0 of the step (g: the force per unit E* of the tip shape, contact.unit_force; for a sphere g' = 2a,
a = sqrt(R d0)). So E* = k r / g'(d0), E = (1 - nu^2) E*; JKR uses the contact radius of the static JKR fit,
S = 2 E* a(d0). E' = Re E, E'' = Im E.
"""

import dataclasses
import json
import math
from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar, nnls
from scipy.signal import butter, filtfilt, savgol_filter

from . import contact

OUTPUT_PIEZO, OUTPUT_CLEANDRIVE, OUTPUT_FORCE = 0, 1, 2
OUTPUT_NAMES = {OUTPUT_PIEZO: "Piezo-Modulation", OUTPUT_CLEANDRIVE: "CleanDrive Modulation",
                OUTPUT_FORCE: "Force-Modulation"}
META_CHANNEL = "Sampler Meta Channel"
REFERENCE_CHANNEL = "Analyzer 2 Reference"
SWEEP_NAME = "vea sweep"                    # segments whose name starts with this (case ignored) are VEA sweeps
VALUES = [("E'", "Pa"), ("E''", "Pa"), ("tan δ", ""), ("indentation", "m"), ("indentation amplitude", "m"),
          ("force amplitude", "N"), ("phase", "°")]


class VEAError(Exception):
    pass


# ---------------------------------------------------------------- sweep configuration

@dataclasses.dataclass
class SweepConfig:
    output_id: int
    start_frequency: float
    end_frequency: float
    frequency_points: int
    sweep_type: int                         # 0 linear, 1 logarithmic
    sweep_direction: int                    # 0 up, 1 down
    amplitude: float = math.nan             # modulation amplitude, m (Piezo) as set
    sines: int = 0                          # sine periods per step

    @classmethod
    def from_json(cls, text: str) -> "SweepConfig":
        try:
            p = json.loads(text)["property"]
            value = lambda key, default=None: p[key]["value"] if key in p else default      # noqa: E731
            return cls(int(float(value("output_id"))), float(value("start_frequency")), float(value("end_frequency")),
                       int(float(value("frequency_datapoints"))), int(float(value("sweep_type"))),
                       int(float(value("sweep_direction"))), float(value("modulation_amplitude", "nan")),
                       int(float(value("sines_number", 0))))
        except (KeyError, ValueError, TypeError) as e:
            raise VEAError(f"incomplete sweep configuration ({e})")

    @property
    def mode(self) -> str:
        return OUTPUT_NAMES.get(self.output_id, f"unsupported (output_id {self.output_id})")

    def frequencies(self) -> np.ndarray:
        """ Frequency of every step in the order they were measured. """
        n = self.frequency_points
        if n < 2:
            raise VEAError("a sweep needs at least two frequencies")
        if self.sweep_type == 1:
            values = np.exp(np.linspace(math.log(self.start_frequency), math.log(self.end_frequency), n))
        else:
            values = np.linspace(self.start_frequency, self.end_frequency, n)
        return values[::-1].copy() if self.sweep_direction == 1 else values


def sweep_segments(spec) -> list:
    """ Names of the VEA sweep segments of a SpecFile. """
    return [s.name for s in spec.segments if s.name.lower().startswith(SWEEP_NAME)]


def sweep_config(spec, segment: str) -> SweepConfig:
    text = spec.segment_attrs(segment).get("segment_configuration")
    if not text:
        raise VEAError(f"'{segment}' has no sweep configuration.")
    return SweepConfig.from_json(text)


# ---------------------------------------------------------------- demodulation

def step_offsets(meta: np.ndarray, steps: int) -> np.ndarray:
    """ Start of every frequency step and the end of the last (the sampler meta channel changes at every step).
        A block before the first step and a marker block after the last are dropped (the shorter one if only one
        of them is there). """
    meta = np.asarray(meta)
    edges = np.concatenate(([0], np.flatnonzero(np.diff(meta) != 0) + 1, [len(meta)]))
    extra = len(edges) - 1 - steps
    if extra == 2:
        first = 1
    elif extra == 1:
        first = 1 if edges[1] - edges[0] < edges[-1] - edges[-2] else 0
    elif extra == 0:
        first = 0
    else:
        raise VEAError(f"found {len(edges) - 1} blocks in the sampler meta channel for {steps} frequency steps")
    return edges[first:first + steps + 1]


def _lowpass(block: np.ndarray, time: np.ndarray, frequency: float) -> np.ndarray:
    span = time[-1] - time[0]
    if span <= 0 or block.shape[1] < 30:
        return block
    nyquist = 0.5 * (block.shape[1] - 1) / span
    if 2.0 * frequency >= nyquist:
        return block
    b, a = butter(5, 2.0 * frequency / nyquist)
    return filtfilt(b, a, block, axis=1)


def _smooth(amplitude: np.ndarray) -> np.ndarray:
    steps = amplitude.shape[1]
    window = max(5, (steps // 3) | 1)
    if window > steps:
        return amplitude
    magnitude = savgol_filter(np.abs(amplitude), window, 3, axis=1)
    phase = savgol_filter(np.unwrap(np.angle(amplitude), axis=1), window, 3, axis=1)
    return magnitude * np.exp(1j * phase)


def demodulate(signals: np.ndarray, time: np.ndarray, offsets: np.ndarray, frequencies: np.ndarray,
               portion: float = 0.4, lowpass: bool = False, smooth: bool = False) -> tuple:
    """ Lock-in detection of several signals (rows) at the known frequency of every step: the central portion of the
        step is fitted with a sin(wt) + b cos(wt) + c by linear least squares (the exact sine fit for a known
        frequency). Returns (complex amplitude a + ib = A exp(i phi) of A sin(wt + phi), mean c), each (rows, steps). """
    signals = np.atleast_2d(np.asarray(signals, float))
    rows, steps = signals.shape[0], len(frequencies)
    amplitude = np.empty((rows, steps), dtype=complex)
    mean = np.empty((rows, steps))
    for i in range(steps):
        first, last = int(offsets[i]), int(offsets[i + 1])
        block, step_time = signals[:, first:last], np.asarray(time[first:last], float)
        if lowpass:
            block = _lowpass(block, step_time, frequencies[i])
        margin = int((last - first) * 0.5 * (1.0 - portion))
        keep = slice(margin, (last - first) - margin)
        t = step_time[keep] - step_time[0]
        if t.size < 4:
            raise VEAError(f"step {i + 1} has too few points")
        phase = 2.0 * math.pi * frequencies[i] * t
        design = np.column_stack((np.sin(phase), np.cos(phase), np.ones_like(phase)))
        coefficients = np.linalg.lstsq(design, block[:, keep].T, rcond=None)[0]
        amplitude[:, i] = coefficients[0] + 1j * coefficients[1]
        mean[:, i] = coefficients[2]
    return (_smooth(amplitude) if smooth else amplitude), mean


# ---------------------------------------------------------------- settings and results

@dataclasses.dataclass
class VEASettings:
    portion: float = 0.4                    # central part of every step used for the sine fit
    z_delay: float = 0.0                    # s, delay of the Z signal behind the deflection (not for CleanDrive)
    use_reference: bool = True              # phase of the Analyzer 2 Reference removed (needed for CleanDrive)
    lowpass: bool = False                   # Butterworth low-pass (2 f) of the raw data of every step
    smooth: bool = False                    # Savitzky-Golay of amplitude and phase over the frequencies
    model: str = "power_viscous"            # fit of the sweep: none, power (law) or power_viscous (+ i w mu)


@dataclasses.dataclass
class Demodulated:
    deflection: np.ndarray                  # complex amplitude, m
    indentation: np.ndarray                 # complex amplitude, m
    deflection_dc: np.ndarray               # mean, m
    indentation_dc: np.ndarray              # mean, m


@dataclasses.dataclass
class Calibration:
    """ The demodulated sweep of the free cantilever (calibration file), in the frequency order of the sample. """
    frequencies: np.ndarray
    config: SweepConfig
    demod: Demodulated
    name: str = ""


@dataclasses.dataclass
class VEAResult:
    n: int
    segment: str
    config: SweepConfig
    frequencies: np.ndarray                 # Hz, in the order measured
    storage: np.ndarray                     # E', Pa
    loss: np.ndarray                        # E'', Pa
    tangent: np.ndarray                     # E''/E'
    indentation: np.ndarray                 # mean indentation of every step, m
    indentation_amplitude: np.ndarray       # m
    force_amplitude: np.ndarray             # N
    phase: np.ndarray                       # degrees, of the response (force before indentation > 0)
    response: np.ndarray                    # complex, dimensionless
    static: Optional[contact.FitResult] = None
    contact_delta: float = math.nan         # tip position of the contact, m
    error: str = ""
    fit: Optional["ModelFit"] = None        # the model fitted to the sweep (VEASettings.model)
    crossover: float = math.nan             # Hz where the measured tan(delta) crosses 1 (NaN: not in the sweep)

    def values(self, step: int) -> dict:
        """ Values of one frequency step: name -> (value, unit). """
        return {"E'": (float(self.storage[step]), "Pa"), "E''": (float(self.loss[step]), "Pa"),
                "tan δ": (float(self.tangent[step]), ""), "indentation": (float(self.indentation[step]), "m"),
                "indentation amplitude": (float(self.indentation_amplitude[step]), "m"),
                "force amplitude": (float(self.force_amplitude[step]), "N"), "phase": (float(self.phase[step]), "°")}


# ---------------------------------------------------------------- models of the sweep

REFERENCE_TIME = 1.0                        # s: E0 is the modulus at w = 1/t0, as Ana2's power-law fit of force curves
MODELS = [("none", "None"), ("power", "Power law"), ("power_viscous", "Power law + viscosity")]
MODEL_VALUES = [("E0", "Pa"), ("fluidity β", ""), ("viscosity μ", "Pa·s"), ("crossover", "Hz"),
                ("relaxation time", "s"), ("fit R²", "")]


@dataclasses.dataclass
class ModelFit:
    """ E*(w) = E0 (i w t0)^beta [+ i w mu]: structural damping (power-law rheology, 0 = elastic solid, 1 = liquid)
        and a Newtonian viscous term. t0 = REFERENCE_TIME. """
    model: str
    e0: float                               # Pa, |E*| of the power law at w = 1/t0
    beta: float                             # fluidity
    mu: float                               # Pa s (0 for the plain power law)
    crossover: float                        # Hz where E' = E'' (NaN: none)
    extrapolated: bool                      # the crossover lies outside the sweep
    r2: float                               # of the complex modulus, relative to the data
    f_min: float = math.nan
    f_max: float = math.nan

    def modulus(self, frequencies) -> np.ndarray:
        w = 2.0 * np.pi * np.asarray(frequencies, float)
        return self.e0 * (1j * w * REFERENCE_TIME) ** self.beta + 1j * w * self.mu

    @property
    def relaxation_time(self) -> float:
        return 1.0 / (2.0 * math.pi * self.crossover) if self.crossover > 0 else math.nan

    def values(self) -> dict:
        return {"E0": (self.e0, "Pa"), "fluidity β": (self.beta, ""),
                "viscosity μ": (self.mu if self.model == "power_viscous" else math.nan, "Pa·s"),
                "crossover": (self.crossover, "Hz"), "relaxation time": (self.relaxation_time, "s"),
                "fit R²": (self.r2, "")}


def measured_crossover(frequencies: np.ndarray, tangent: np.ndarray) -> float:
    """ Hz where tan(delta) crosses 1 between two measured frequencies (log interpolation); NaN if it does not. """
    order = np.argsort(frequencies)
    f, t = np.asarray(frequencies, float)[order], np.asarray(tangent, float)[order]
    good = np.isfinite(t) & (f > 0)
    f, t = f[good], t[good]
    for i in range(len(f) - 1):
        if (t[i] - 1.0) * (t[i + 1] - 1.0) <= 0 and t[i] != t[i + 1]:
            a = (1.0 - t[i]) / (t[i + 1] - t[i])
            return float(math.exp(math.log(f[i]) + a * (math.log(f[i + 1]) - math.log(f[i]))))
    return math.nan


def _crossover(e0: float, beta: float, mu: float) -> float:
    """ Hz where E' = E'' of the model: E0 (w t0)^b cos(pi b/2) = E0 (w t0)^b sin(pi b/2) + w mu. """
    c, s = math.cos(math.pi * beta / 2.0), math.sin(math.pi * beta / 2.0)
    if c - s <= 0 or not mu > 0 or beta >= 1.0:       # liquid-like (beta >= 0.5) or no viscosity: no crossover
        return math.nan
    w = (e0 * REFERENCE_TIME ** beta * (c - s) / mu) ** (1.0 / (1.0 - beta))
    return w / (2.0 * math.pi)


def fit_model(frequencies: np.ndarray, modulus: np.ndarray, model: str = "power_viscous") -> ModelFit:
    """ Fits E*(w) = E0 (i w t0)^beta [+ i w mu] to the complex moduli of a sweep, every point weighted by 1/|E*|
        (equal relative errors). For a given beta the model is linear in E0 and mu (>= 0, non-negative least squares);
        beta is searched in [0, 1]. """
    f = np.asarray(frequencies, float)
    e = np.asarray(modulus, complex)
    good = np.isfinite(e) & (f > 0) & (np.abs(e) > 0)
    f, e = f[good], e[good]
    if f.size < 3:
        raise VEAError("too few frequencies with a modulus to fit")
    w = 2.0 * np.pi * f
    weight = 1.0 / np.abs(e)
    target = np.concatenate([(e.real * weight), (e.imag * weight)])
    viscous = model == "power_viscous"

    def solve(beta):
        power = (1j * w * REFERENCE_TIME) ** beta * weight
        columns = [np.concatenate([power.real, power.imag])]
        if viscous:
            columns.append(np.concatenate([np.zeros_like(w), w * weight]))
        a = np.column_stack(columns)
        scale = np.abs(a).max(axis=0)
        scale[scale == 0] = 1.0
        x, residual = nnls(a / scale, target)
        return x / scale, residual

    grid = np.linspace(0.0, 1.0, 101)
    costs = [solve(b)[1] for b in grid]
    i = int(np.argmin(costs))
    best = minimize_scalar(lambda b: solve(b)[1], bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 100)]),
                           method="bounded", options={"xatol": 1e-5})
    beta = float(best.x)
    (e0, *rest), residual = solve(beta)
    mu = float(rest[0]) if viscous else 0.0
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - residual ** 2 / total if total > 0 else math.nan
    crossover = _crossover(float(e0), beta, mu)
    extrapolated = bool(math.isfinite(crossover) and not (f.min() <= crossover <= f.max()))
    return ModelFit(model, float(e0), beta, mu, crossover, extrapolated, float(r2), float(f.min()), float(f.max()))


# ---------------------------------------------------------------- the analysis

class VEAAnalysis:
    """ VEA of a SpecFile: the static fit of every point comes from a ForceAnalysis (contact point, and the model and
        tip for the geometry), the sweep from its VEA segment. """

    def __init__(self, analysis, segment: Optional[str] = None, settings: Optional[VEASettings] = None,
                 calibration: Optional[Calibration] = None):
        self.analysis = analysis
        self.spec = analysis.spec
        names = sweep_segments(self.spec)
        if not names:
            raise VEAError(f"{self.spec.path.name} has no VEA sweep.")
        self.segment = segment or names[0]
        self.config = sweep_config(self.spec, self.segment)
        if self.config.output_id not in OUTPUT_NAMES:
            raise VEAError(f"'{self.segment}': {self.config.mode} is not supported.")
        self.settings = settings or VEASettings()
        self.calibration = calibration

    # -- the signals of one sweep
    def _sweep(self, spec, n: int, sign: float, baseline=None, k: Optional[float] = None) -> tuple:
        """ (time, deflection in m, x towards the sample in m, meta, reference or None) of the sweep of curve n. """
        a = self.analysis
        x_channel, y_channel = a.channels()
        segment = self.segment if spec is self.spec else sweep_segments(spec)[0]
        t = spec.data(segment, "Time", n)
        y = spec.data(segment, y_channel, n)
        x = spec.data(segment, x_channel, n) * sign
        m = min(t.size, y.size, x.size)
        t, y, x = t[:m], y[:m], x[:m]
        from .spectroscopy import _to_force
        k = a.spring_constant if k is None else k
        force = _to_force(y, spec.unit(segment, y_channel), k, a.sensitivity)
        if baseline is not None:
            force = force - baseline(x)
        meta = spec.data(segment, META_CHANNEL, n)[:m]
        names = spec.segment(segment).channels
        reference = spec.data(segment, REFERENCE_CHANNEL, n)[:m] if REFERENCE_CHANNEL in names else None
        return t, force / k, x, meta, reference

    def _demodulate(self, t, deflection, indentation, x, meta, reference, config: SweepConfig) -> Demodulated:
        s = self.settings
        frequencies = config.frequencies()
        offsets = step_offsets(meta, config.frequency_points)
        delayed = s.z_delay != 0.0 and config.output_id != OUTPUT_CLEANDRIVE
        rows = [deflection, indentation] + ([x] if delayed else [])
        use_reference = s.use_reference and reference is not None
        if use_reference:
            rows.append(reference)
        amplitude, mean = demodulate(np.vstack(rows), t, offsets, frequencies, s.portion, s.lowpass, s.smooth)
        if delayed:
            # the x term of the indentation x - deflection comes late by z_delay: advance it
            amplitude[1] += amplitude[2] * (np.exp(2j * np.pi * frequencies * s.z_delay) - 1.0)
            amplitude = np.delete(amplitude, 2, axis=0)
        if use_reference:
            rotation = np.exp(-1j * np.angle(amplitude[-1]))
            amplitude[0] *= rotation
            amplitude[1] *= rotation
        return Demodulated(amplitude[0], amplitude[1], mean[0], mean[1])

    def load_calibration(self, spec_calibration, name: str = "") -> Calibration:
        """ The calibration (free cantilever) from its SpecFile: its first VEA sweep, first point, ordered like the
            sample's frequencies. """
        names = sweep_segments(spec_calibration)
        if not names:
            raise VEAError("The calibration file has no VEA sweep.")
        config = sweep_config(spec_calibration, names[0])
        if config.output_id != self.config.output_id:
            raise VEAError(f"The calibration sweep is {config.mode}, the sample's {self.config.mode}.")
        mine, theirs = self.config.frequencies(), config.frequencies()
        if len(mine) != len(theirs) or not np.allclose(np.sort(mine), np.sort(theirs), rtol=1e-3):
            raise VEAError(f"The calibration sweep ({config.start_frequency:g}-{config.end_frequency:g} Hz, "
                           f"{config.frequency_points} points) has other frequencies than the sample "
                           f"({self.config.start_frequency:g}-{self.config.end_frequency:g} Hz, "
                           f"{self.config.frequency_points} points).")
        order = np.empty(len(mine), dtype=int)
        order[np.argsort(mine)] = np.argsort(theirs)
        if self.analysis._sign is None:                 # the direction of Z, from the sample's first curve
            self.analysis.curve(0, fit=False)
        t, deflection, x, meta, reference = self._sweep(spec_calibration, 0, self.analysis._sign)
        d = self._demodulate(t, deflection, x - deflection, x, meta, reference, config)
        demod = Demodulated(d.deflection[order], d.indentation[order], d.deflection_dc[order],
                            d.indentation_dc[order])
        self.calibration = Calibration(mine, self.config, demod, name)
        return self.calibration

    def _contact_stiffness_per_modulus(self, depth: np.ndarray, fit: Optional[contact.FitResult],
                                       contact_x: float = math.nan) -> np.ndarray:
        """ The contact stiffness per unit reduced modulus, dg/dh (m) at the mean indentations: S = E* dg/dh. With
            the tip, shape and sample thickness of the static analysis; JKR: 2a from the static JKR fit. """
        s = self.analysis.settings
        thickness = s.thickness_at(contact_x) if s.thickness_mode != "off" else math.inf
        tip = s.tip(thickness if math.isfinite(thickness) and thickness > 0 else math.inf)
        depth = np.where(depth > 0, depth, np.nan)
        if s.model == "jkr" and fit is not None and math.isfinite(fit.work_of_adhesion) and tip.shape == "sphere":
            return 2.0 * jkr_contact_radius(depth, tip.radius, fit.reduced_modulus, fit.work_of_adhesion)
        step = np.maximum(depth * 1e-4, 1e-13)
        g = lambda h: contact.unit_force(h, tip)                                         # noqa: E731
        return (g(depth + step) - g(depth - step)) / (2.0 * step)

    def analyze(self, n: int) -> VEAResult:
        """ The sweep of curve n: the static curve and fit first (contact point), then the moduli. """
        a, s = self.analysis, self.analysis.settings
        frequencies = self.config.frequencies()
        empty = np.full(len(frequencies), np.nan)

        def failed(message, curve=None):
            return VEAResult(n, self.segment, self.config, frequencies, empty, empty, empty, empty, empty, empty,
                             empty, empty.astype(complex), curve.fit if curve else None, math.nan, message)

        try:
            curve = a.curve(n)
        except Exception as e:
            return failed(f"Static curve: {e}")
        if curve.fit is None or not curve.fit.success:
            return failed(f"No fit of the static curve: {curve.error or 'the fit failed'}", curve)
        if self.config.output_id == OUTPUT_CLEANDRIVE and self.calibration is None:
            return failed("CleanDrive Modulation needs a calibration measurement (the free cantilever).", curve)
        contact_delta = curve.fit.contact_point
        k = curve.spring_constant
        baseline = curve.approach.baseline if curve.approach is not None else None
        try:
            t, deflection, x, meta, reference = self._sweep(self.spec, n, a._sign, baseline, k)
            indentation = x - deflection - contact_delta                     # tip position into the sample
            d = self._demodulate(t, deflection, indentation, x, meta, reference, self.config)
        except (VEAError, ValueError, KeyError) as e:
            return failed(str(e), curve)
        depth = d.indentation_dc
        with np.errstate(all="ignore"):
            if self.config.output_id == OUTPUT_CLEANDRIVE:
                c = self.calibration.demod
                depth = depth + (c.deflection_dc - c.deflection_dc[0])     # drift of the free cantilever
                response = c.deflection / d.deflection - 1.0
            else:
                response = d.deflection / d.indentation
                if self.config.output_id == OUTPUT_PIEZO and self.calibration is not None:
                    c = self.calibration.demod
                    response = response - c.deflection / c.indentation    # hydrodynamic drag
            stiffness = self._contact_stiffness_per_modulus(depth, curve.fit, curve.contact_x)
            reduced = k * response / stiffness
            modulus = (1.0 - s.poisson ** 2) * reduced
            storage, loss = modulus.real, modulus.imag
            tangent = loss / storage
        result = VEAResult(n, self.segment, self.config, frequencies, storage, loss, tangent, depth,
                           np.abs(d.indentation), k * np.abs(d.deflection), np.degrees(np.angle(response)), response,
                           curve.fit, contact_delta)
        result.crossover = measured_crossover(frequencies, tangent)
        if self.settings.model != "none":
            try:
                result.fit = fit_model(frequencies, modulus, self.settings.model)
            except VEAError:
                result.fit = None
        return result

    def transient(self, n: int, step: int) -> tuple:
        """ (time from the step start in s, force in N, indentation in m) of one frequency step of curve n, for a
            plot: the measured signals and the part used for the fit (a boolean array). """
        a = self.analysis
        curve = a.curve(n, fit=True)
        contact_delta = curve.fit.contact_point if curve.fit is not None else curve.contact_delta
        baseline = curve.approach.baseline if curve.approach is not None else None
        t, deflection, x, meta, _ = self._sweep(self.spec, n, a._sign, baseline, curve.spring_constant)
        offsets = step_offsets(meta, self.config.frequency_points)
        first, last = int(offsets[step]), int(offsets[step + 1])
        margin = int((last - first) * 0.5 * (1.0 - self.settings.portion))
        used = np.zeros(last - first, bool)
        used[margin:(last - first) - margin] = True
        part = slice(first, last)
        return (t[part] - t[first], deflection[part] * curve.spring_constant,
                x[part] - deflection[part] - contact_delta, used)


def jkr_contact_radius(depth: np.ndarray, radius: float, reduced_modulus: float, work: float) -> np.ndarray:
    """ Contact radius a of the JKR contact at the indentations depth (stable branch):
        depth = a^2/R - sqrt(2 pi W a / E*). NaN below the pull-off indentation. """
    depth = np.atleast_1d(np.asarray(depth, float))
    out = np.full(depth.shape, np.nan)
    if not (radius > 0 and reduced_modulus > 0 and work >= 0):
        return out
    # a on a log grid from far below the pull-off radius to deep: depth(a) rises on the stable branch
    a_min = (math.pi * work * radius ** 2 / (8.0 * reduced_modulus)) ** (1.0 / 3.0) if work > 0 else 0.0
    grid = np.geomspace(max(a_min, 1e-12), max(10.0 * math.sqrt(radius * np.nanmax(np.abs(depth), initial=1e-9))
                                                + 10.0 * a_min, 1e-9), 4000)
    d_grid = grid ** 2 / radius - np.sqrt(2.0 * math.pi * work * grid / reduced_modulus)
    good = np.isfinite(depth) & (depth >= d_grid[0])
    out[good] = np.interp(depth[good], d_grid, grid)
    return out
