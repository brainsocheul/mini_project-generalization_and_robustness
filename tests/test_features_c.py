"""Check the Praat extraction on synthetic vowels with known period perturbation.

Run:  python tests/test_features_c.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import parselmouth

spec = importlib.util.spec_from_file_location(
    "extract_c", Path(__file__).resolve().parents[1] / "scripts" / "02_extract_features_c.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def pulse_train(periods, sr=16000):
    """Damped 700 Hz resonance restarted at each glottal pulse (sub-sample pulse times)."""
    onsets = np.cumsum(np.r_[0.01, periods])
    t = np.arange(int((onsets[-1] + 0.05) * sr)) / sr
    x = np.zeros_like(t)
    for on in onsets:
        d = t - on
        k = (d >= 0) & (d < 0.03)
        x[k] += np.exp(-d[k] * 300) * np.sin(2 * np.pi * 700 * d[k])
    return parselmouth.Sound(0.5 * x / np.abs(x).max(), sampling_frequency=sr)


def main() -> None:
    n = 400
    steady = ex.features(pulse_train(np.full(n, 0.008)))
    # alternating 8.04 / 7.96 ms: local = 0.08/8 = 1.0 %, rap = (2/3) * local
    alt = ex.features(pulse_train(0.008 + 0.00004 * (-1.0) ** np.arange(n)))
    print("steady jitter_local %.5f" % steady["jitter_local"])
    print("alternating jitter_local %.5f, rap %.5f, ddp/rap %.3f"
          % (alt["jitter_local"], alt["jitter_rap"], alt["jitter_ddp"] / alt["jitter_rap"]))
    assert steady["jitter_local"] < 0.001
    assert abs(alt["jitter_local"] - 0.010) < 0.0015
    assert abs(alt["jitter_rap"] / alt["jitter_local"] - 2 / 3) < 0.05
    assert abs(alt["jitter_ddp"] / alt["jitter_rap"] - 3) < 1e-6
    assert abs(steady["qc_f0_median"] - 125) < 1
    print("ok")


if __name__ == "__main__":
    main()
