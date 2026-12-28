"""I/O and spectral preprocessing for real microphone-array measurements.

The project keeps these utilities deliberately dependency-light. NumPy `.npy`/
`.npz` inputs work without optional packages. MATLAB `.mat` and NI `.tdms`
files are supported when `scipy` and `nptdms` are installed, respectively.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


@dataclass
class RealAcousticData:
    """Container for either raw time signals or precomputed CSMs.

    Attributes
    ----------
    kind:
        Either "signals" or "csm".
    signals:
        Raw microphone signals with shape (samples, microphones), if present.
    fs:
        Sampling rate in Hz for raw signals.
    csm:
        Cross-spectral matrices with shape (frequencies, microphones, microphones),
        if present.
    freqs:
        Frequency vector in Hz for `csm`.
    mic_positions:
        Optional measured microphone positions with shape (microphones, 3).
    metadata:
        Any extra fields parsed from the input file.
    """

    kind: str
    signals: Optional[np.ndarray] = None
    fs: Optional[float] = None
    csm: Optional[np.ndarray] = None
    freqs: Optional[np.ndarray] = None
    mic_positions: Optional[np.ndarray] = None
    metadata: Optional[dict] = None


def _pick_key(mapping: dict, candidates: Iterable[str], explicit: Optional[str] = None):
    if explicit is not None:
        if explicit not in mapping:
            raise KeyError(f"Requested data key {explicit!r} not found. Available keys: {list(mapping)}")
        return mapping[explicit]
    for key in candidates:
        if key in mapping:
            return mapping[key]
    return None


def orient_signals(signals: np.ndarray, n_mics: int = 32) -> np.ndarray:
    """Return signals with shape (samples, microphones).

    Many acquisition systems save data as (channels, samples). This helper
    transposes automatically when one axis equals `n_mics`.
    """
    x = np.asarray(signals)
    if x.ndim != 2:
        raise ValueError(f"Raw signals must be 2-D, got shape {x.shape}")
    if x.shape[1] == n_mics:
        return np.asarray(x, dtype=np.float64)
    if x.shape[0] == n_mics:
        return np.asarray(x.T, dtype=np.float64)
    # Fall back to treating the smaller dimension as channels.
    if x.shape[0] < x.shape[1]:
        return np.asarray(x.T, dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def load_real_data(
    path: str | Path,
    *,
    data_key: Optional[str] = None,
    fs: Optional[float] = None,
    n_mics: int = 32,
) -> RealAcousticData:
    """Load raw wind-turbine microphone data or precomputed CSMs.

    Supported formats
    -----------------
    `.npz`
        Either raw signals under `signals`, `data`, `x`, or `pressure`; or CSMs
        under `csm`, `csms`, or `C`, with frequencies under `freqs` or
        `frequencies`.
    `.npy`
        Raw 2-D signals by default. A 3-D array is treated as CSMs, in which case
        `freqs` must be supplied later by the caller or stored separately.
    `.mat`
        Same key conventions as `.npz`, requires `scipy`.
    `.tdms`
        Reads all numeric channels and stacks them as microphones, requires
        `nptdms`. If the TDMS file does not include a waveform increment, pass
        `fs` explicitly.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    meta: dict = {"path": str(path)}

    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            keys = list(npz.keys())
            mapping = {k: npz[k] for k in keys}
        csm = _pick_key(mapping, ["csm", "csms", "C", "CSM"], data_key if data_key in mapping and np.asarray(mapping[data_key]).ndim == 3 else None)
        freqs = _pick_key(mapping, ["freqs", "frequencies", "frequency_hz", "f"])
        mic_positions = _pick_key(mapping, ["mic_positions", "microphone_positions", "mics"])
        if csm is not None and np.asarray(csm).ndim == 3:
            if freqs is None:
                raise ValueError("A CSM .npz input must contain frequency vector under `freqs` or `frequencies`.")
            return RealAcousticData(
                kind="csm",
                csm=hermitianize(np.asarray(csm, dtype=np.complex64)),
                freqs=np.asarray(freqs, dtype=np.float64).ravel(),
                mic_positions=None if mic_positions is None else np.asarray(mic_positions, dtype=np.float64),
                metadata={**meta, "keys": keys},
            )
        signals = _pick_key(mapping, ["signals", "data", "x", "pressure", "p"], data_key)
        if signals is None:
            raise ValueError(f"Could not find signals or CSM in {path}. Available keys: {keys}")
        fs_value = fs if fs is not None else _pick_key(mapping, ["fs", "sample_rate", "sampling_rate"])
        if fs_value is None:
            raise ValueError("Raw-signal .npz input must contain `fs`/`sample_rate`, or pass --fs.")
        return RealAcousticData(
            kind="signals",
            signals=orient_signals(np.asarray(signals), n_mics=n_mics),
            fs=float(np.asarray(fs_value).squeeze()),
            mic_positions=None if mic_positions is None else np.asarray(mic_positions, dtype=np.float64),
            metadata={**meta, "keys": keys},
        )

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 3:
            return RealAcousticData(kind="csm", csm=hermitianize(arr.astype(np.complex64)), fs=fs, metadata=meta)
        return RealAcousticData(kind="signals", signals=orient_signals(arr, n_mics=n_mics), fs=fs, metadata=meta)

    if suffix == ".mat":
        try:
            from scipy.io import loadmat  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Loading .mat files requires scipy. Install with `pip install scipy`.") from exc
        mat = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
        csm = _pick_key(mat, ["csm", "csms", "C", "CSM"], data_key if data_key in mat and np.asarray(mat[data_key]).ndim == 3 else None)
        freqs = _pick_key(mat, ["freqs", "frequencies", "frequency_hz", "f"])
        mic_positions = _pick_key(mat, ["mic_positions", "microphone_positions", "mics"])
        if csm is not None and np.asarray(csm).ndim == 3:
            if freqs is None:
                raise ValueError("A CSM .mat input must contain a frequency vector or use .npz with `freqs`.")
            return RealAcousticData(
                kind="csm",
                csm=hermitianize(np.asarray(csm, dtype=np.complex64)),
                freqs=np.asarray(freqs, dtype=np.float64).ravel(),
                mic_positions=None if mic_positions is None else np.asarray(mic_positions, dtype=np.float64),
                metadata={**meta, "keys": list(mat)},
            )
        signals = _pick_key(mat, ["signals", "data", "x", "pressure", "p"], data_key)
        if signals is None:
            raise ValueError(f"Could not find signals or CSM in {path}. Available keys: {list(mat)}")
        fs_value = fs if fs is not None else _pick_key(mat, ["fs", "sample_rate", "sampling_rate"])
        if fs_value is None:
            raise ValueError("Raw-signal .mat input must contain `fs`/`sample_rate`, or pass --fs.")
        return RealAcousticData(
            kind="signals",
            signals=orient_signals(np.asarray(signals), n_mics=n_mics),
            fs=float(np.asarray(fs_value).squeeze()),
            mic_positions=None if mic_positions is None else np.asarray(mic_positions, dtype=np.float64),
            metadata={**meta, "keys": list(mat)},
        )

    if suffix == ".tdms":
        try:
            from nptdms import TdmsFile  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Loading .tdms files requires nptdms. Install with `pip install nptdms`.") from exc
        tdms = TdmsFile.read(path)
        channels = []
        channel_names = []
        inferred_fs = fs
        for group in tdms.groups():
            for ch in group.channels():
                arr = np.asarray(ch[:])
                if arr.ndim == 1 and np.issubdtype(arr.dtype, np.number) and arr.size > 0:
                    channels.append(arr.astype(np.float64))
                    channel_names.append(f"{group.name}/{ch.name}")
                    if inferred_fs is None:
                        dt = ch.properties.get("wf_increment")
                        if dt is not None and float(dt) > 0:
                            inferred_fs = 1.0 / float(dt)
        if not channels:
            raise ValueError("No numeric channels found in TDMS file.")
        min_len = min(ch.size for ch in channels)
        signals = np.stack([ch[:min_len] for ch in channels], axis=1)
        if inferred_fs is None:
            raise ValueError("Could not infer TDMS sampling rate. Pass --fs explicitly.")
        return RealAcousticData(
            kind="signals",
            signals=orient_signals(signals, n_mics=min(n_mics, signals.shape[1])),
            fs=float(inferred_fs),
            metadata={**meta, "channel_names": channel_names},
        )

    raise ValueError(f"Unsupported input format {suffix!r}. Use .npz, .npy, .mat, or .tdms.")


def hermitianize(csm: np.ndarray) -> np.ndarray:
    """Force a stack of CSMs to be Hermitian."""
    C = np.asarray(csm)
    if C.ndim == 2:
        C = C[None, ...]
    if C.ndim != 3 or C.shape[-1] != C.shape[-2]:
        raise ValueError(f"CSM must have shape (F, M, M), got {C.shape}")
    return 0.5 * (C + np.swapaxes(C.conj(), -1, -2))


def compute_csm_stft(
    signals: np.ndarray,
    fs: float,
    *,
    nperseg: int = 4096,
    overlap: float = 0.5,
    window: str = "hann",
    remove_mean: bool = True,
    max_segments: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute averaged narrowband CSMs from raw time-domain signals.

    Returns
    -------
    freqs:
        Frequency vector for the one-sided FFT.
    csm:
        Complex CSM stack with shape (len(freqs), microphones, microphones).

    Notes
    -----
    The scaling is suitable for relative source maps and comparisons across
    methods. Absolute SPL requires calibration constants and a careful PSD
    convention, which should be supplied with the measurement metadata.
    """
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("signals must have shape (samples, microphones)")
    n_samples, n_mics = x.shape
    if remove_mean:
        x = x - np.mean(x, axis=0, keepdims=True)
    nperseg = int(nperseg)
    if nperseg <= 0 or nperseg > n_samples:
        raise ValueError(f"nperseg must be in [1, {n_samples}], got {nperseg}")
    hop = max(1, int(round(nperseg * (1.0 - float(overlap)))))
    starts = np.arange(0, n_samples - nperseg + 1, hop)
    if max_segments is not None:
        starts = starts[: int(max_segments)]
    if starts.size == 0:
        raise ValueError("No STFT segments available. Reduce nperseg or check input length.")

    if window.lower() in {"hann", "hanning"}:
        win = np.hanning(nperseg)
    elif window.lower() in {"rect", "boxcar", "none"}:
        win = np.ones(nperseg)
    else:
        raise ValueError("Supported windows: hann, rect")
    win_norm = np.sum(win**2).clip(min=1e-12)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / float(fs))
    csm = np.zeros((freqs.size, n_mics, n_mics), dtype=np.complex128)

    for start in starts:
        seg = x[start : start + nperseg, :] * win[:, None]
        X = np.fft.rfft(seg, axis=0) / np.sqrt(win_norm)
        csm += np.einsum("fm,fn->fmn", X, X.conj(), optimize=True)
    csm /= float(starts.size)
    return freqs.astype(np.float64), hermitianize(csm.astype(np.complex64))


def octave_band_bounds(center_hz: float, fraction: int = 3) -> tuple[float, float]:
    """Return fractional-octave band bounds around `center_hz`."""
    factor = 2.0 ** (1.0 / (2.0 * int(fraction)))
    return float(center_hz) / factor, float(center_hz) * factor


def average_csm_band(
    freqs: np.ndarray,
    csm: np.ndarray,
    center_hz: float,
    *,
    fraction: int = 3,
) -> tuple[np.ndarray, dict]:
    """Average CSM bins inside a fractional-octave band.

    If no bin falls inside the band, the nearest bin is used and the returned
    metadata marks `used_nearest_bin=True`.
    """
    f = np.asarray(freqs, dtype=np.float64).ravel()
    C = hermitianize(csm)
    if C.shape[0] != f.size:
        raise ValueError(f"freq vector length {f.size} does not match CSM stack {C.shape}")
    lo, hi = octave_band_bounds(center_hz, fraction=fraction)
    mask = (f >= lo) & (f <= hi)
    used_nearest = False
    if not np.any(mask):
        idx = int(np.argmin(np.abs(f - float(center_hz))))
        mask[idx] = True
        used_nearest = True
    C_band = np.mean(C[mask], axis=0)
    meta = {
        "center_hz": float(center_hz),
        "band_low_hz": lo,
        "band_high_hz": hi,
        "n_bins": int(np.sum(mask)),
        "freq_min_used_hz": float(np.min(f[mask])),
        "freq_max_used_hz": float(np.max(f[mask])),
        "used_nearest_bin": bool(used_nearest),
    }
    return hermitianize(C_band)[0], meta
