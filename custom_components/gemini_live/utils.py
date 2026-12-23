"""Utility functions for audio processing."""

import logging
import math
import struct

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is supplied by Home Assistant
    np = None


def set_detailed_logging(enabled: bool) -> None:
    """Set package logging verbosity for live model providers."""
    level = logging.DEBUG if enabled else logging.NOTSET
    logging.getLogger("custom_components.gemini_live").setLevel(level)

def pcm_to_wav(pcm_data: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit signed PCM mono audio in a WAV container."""
    num_channels = 1
    sample_width = 2  # 16-bit

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm_data),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format code
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        len(pcm_data),
    )
    return header + pcm_data


def streaming_wav_header(sample_rate: int = 16000) -> bytes:
    """Return a WAV header whose data length is terminated by end-of-stream."""
    num_channels = 1
    sample_width = 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        0xFFFFFFFF,
    )


_RESAMPLE_RADIUS = 12
_RESAMPLE_TAPS = 2 * _RESAMPLE_RADIUS
_RESAMPLE_LOOKBEHIND = _RESAMPLE_RADIUS - 1
_RESAMPLE_CUTOFF_HZ = 7200.0


def _build_24k_to_16k_polyphase_filters() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build anti-aliased 2-phase Blackman-windowed sinc FIR filters for 24->16 kHz."""
    fc = _RESAMPLE_CUTOFF_HZ / 24000.0

    def _blackman(x: float) -> float:
        u = (x + _RESAMPLE_RADIUS) / (2.0 * _RESAMPLE_RADIUS)
        return (
            0.42
            - 0.5 * math.cos(2.0 * math.pi * u)
            + 0.08 * math.cos(4.0 * math.pi * u)
        )

    def _sinc(x: float) -> float:
        if x == 0.0:
            return 1.0
        px = math.pi * x
        return math.sin(px) / px

    p0 = [
        2.0 * fc * _sinc(2.0 * fc * (i - _RESAMPLE_LOOKBEHIND)) * _blackman(i - _RESAMPLE_LOOKBEHIND)
        for i in range(_RESAMPLE_TAPS - 1)
    ]
    p0.append(0.0)
    s0 = sum(p0)
    p0 = [v / s0 for v in p0]

    center_p1 = _RESAMPLE_RADIUS - 0.5
    p1 = [
        2.0 * fc * _sinc(2.0 * fc * (i - center_p1)) * _blackman(i - center_p1)
        for i in range(_RESAMPLE_TAPS)
    ]
    s1 = sum(p1)
    p1 = [v / s1 for v in p1]

    return tuple(p0), tuple(p1)


_POLYPHASE_P0, _POLYPHASE_P1 = _build_24k_to_16k_polyphase_filters()
_POLYPHASE_P0_NP = np.array(_POLYPHASE_P0, dtype=np.float64) if np is not None else None
_POLYPHASE_P1_NP = np.array(_POLYPHASE_P1, dtype=np.float64) if np is not None else None


def _convolve_24k_to_16k_numpy(
    samples: list[int], count: int
) -> bytes:
    """Emit ``count`` 16 kHz samples from ``samples`` using NumPy polyphase FIR."""
    if count <= 0:
        return b""
    arr = np.asarray(samples, dtype=np.float64)
    n_pairs = count // 2
    out = np.empty(count, dtype=np.float64)
    if n_pairs:
        base = np.arange(n_pairs) * 3
        p0_idx = base[:, None] + np.arange(_RESAMPLE_TAPS)
        p1_idx = (base + 1)[:, None] + np.arange(_RESAMPLE_TAPS)
        out[0 : 2 * n_pairs : 2] = arr[p0_idx] @ _POLYPHASE_P0_NP
        out[1 : 2 * n_pairs : 2] = arr[p1_idx] @ _POLYPHASE_P1_NP
    if count % 2:
        start = n_pairs * 3
        out[-1] = float(arr[start : start + _RESAMPLE_TAPS] @ _POLYPHASE_P0_NP)
    return np.rint(np.clip(out, -32768.0, 32767.0)).astype("<i2").tobytes()


def _convolve_24k_to_16k_pure(
    samples: list[int], count: int
) -> bytes:
    """Emit ``count`` 16 kHz samples from ``samples`` using pure-Python polyphase FIR."""
    if count <= 0:
        return b""
    output: list[int] = []
    for idx in range(count):
        triplet = idx // 2
        phase = idx % 2
        start = triplet * 3 + phase
        coeffs = _POLYPHASE_P0 if phase == 0 else _POLYPHASE_P1
        acc = sum(
            samples[start + tap] * coeffs[tap] for tap in range(_RESAMPLE_TAPS)
        )
        output.append(max(-32768, min(32767, round(acc))))
    return struct.pack(f"<{len(output)}h", *output)


def _convolve_24k_to_16k(samples: list[int], count: int) -> bytes:
    """Convolve ``samples`` into ``count`` 16 kHz int16 PCM samples."""
    if np is not None:
        return _convolve_24k_to_16k_numpy(samples, count)
    return _convolve_24k_to_16k_pure(samples, count)


def resample_24k_to_16k(data: bytes) -> bytes:
    """Resample raw 16-bit signed PCM mono audio from 24kHz to 16kHz."""
    resampler = PCM24kTo16kStreamResampler()
    return resampler.process(data) + resampler.flush()


class PCM24kTo16kStreamResampler:
    """Preserve 24-to-16 kHz filter state and phase across streaming chunks."""

    def __init__(self) -> None:
        self.reset()

    def process(self, data: bytes) -> bytes:
        """Convert complete three-sample groups and retain tail filter context."""
        if not data:
            return b""
        combined = self._byte_tail + data
        even_len = len(combined) & ~1
        self._byte_tail = combined[even_len:]
        if even_len == 0:
            return b""

        if np is not None:
            new_samples = np.frombuffer(combined[:even_len], dtype="<i2").tolist()
        else:
            num_samples = even_len // 2
            new_samples = list(struct.unpack(f"<{num_samples}h", combined[:even_len]))

        self._samples.extend(new_samples)
        self._total_input_samples += len(new_samples)
        self._has_input = True

        n_triplets = max(0, (len(self._samples) - (_RESAMPLE_TAPS - 2)) // 3)
        if n_triplets == 0:
            return b""

        emit_count = 2 * n_triplets
        pcm = _convolve_24k_to_16k(self._samples, emit_count)
        del self._samples[: 3 * n_triplets]
        self._emitted_outputs += emit_count
        return pcm

    def flush(self) -> bytes:
        """Emit remaining filtered samples at the end of the response."""
        if not self._has_input:
            self.reset()
            return b""
        target_outputs = (self._total_input_samples // 3) * 2 + (
            1 if self._total_input_samples % 3 else 0
        )
        remaining = target_outputs - self._emitted_outputs
        if remaining <= 0:
            self.reset()
            return b""

        last_idx = remaining - 1
        needed = 3 * (last_idx // 2) + (last_idx % 2) + _RESAMPLE_TAPS
        pad_len = max(0, needed - len(self._samples))
        padded = self._samples + ([0] * pad_len)
        pcm = _convolve_24k_to_16k(padded, remaining)
        self.reset()
        return pcm

    def reset(self) -> None:
        """Discard conversion state belonging to an interrupted response."""
        self._byte_tail = b""
        self._samples: list[int] = [0] * _RESAMPLE_LOOKBEHIND
        self._has_input = False
        self._total_input_samples = 0
        self._emitted_outputs = 0


def resample_16k_to_24k(data: bytes) -> bytes:
    """Resample raw 16-bit signed PCM mono audio from 16kHz to 24kHz."""
    num_samples = len(data) // 2
    if num_samples == 0:
        return b""
    samples = struct.unpack(f"<{num_samples}h", data[: num_samples * 2])
    output: list[int] = []
    for index in range(0, num_samples - 1, 2):
        first = samples[index]
        second = samples[index + 1]
        output.extend((first, (first + second) // 2, second))
    if num_samples % 2:
        output.append(samples[-1])
    return struct.pack(f"<{len(output)}h", *output)
