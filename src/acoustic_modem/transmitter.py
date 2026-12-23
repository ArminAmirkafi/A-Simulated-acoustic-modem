
import numpy as np
from pathlib import Path
from scipy.io import wavfile

from .config import ModemConfig
from .encoding import build_frame_bits


def modulate_bits(
    bits: np.ndarray,
    config: ModemConfig
) -> np.ndarray:

    bits = np.asarray(bits)

    if bits.ndim != 1:
        raise ValueError("Bits must be one-dimensional.")

    if not np.all(np.isin(bits, [0, 1])):
        raise ValueError("Bits must contain only 0 and 1.")

    bits = bits.astype(np.uint8)

    N = config.samples_per_symbol
    n = np.arange(N, dtype=np.float64)

    waveform = np.empty(
        len(bits) * N,
        dtype=np.float64
    )

    for index, bit in enumerate(bits):

        frequency = config.f1 if bit == 1 else config.f0

        start = index * N
        end = start + N

        waveform[start:end] = (
            config.amplitude
            * np.cos(
                2 * np.pi * frequency * n / config.fs
            )
        )

    return waveform


def build_transmission(
    text: str,
    config: ModemConfig
):

    frame_bits, payload_bits = build_frame_bits(
        text,
        config.preamble_bits
    )

    waveform = modulate_bits(frame_bits, config)

    return frame_bits, payload_bits, waveform


def calculate_frame_metrics(
    text: str,
    config: ModemConfig
):

    payload_bytes = len(text.encode("ascii"))
    payload_bits = payload_bytes * 8

    total_bits = len(config.preamble_bits) + payload_bits

    total_samples = total_bits * config.samples_per_symbol

    duration = total_samples / config.fs

    payload_rate = (
        payload_bits / duration if duration else 0.0
    )

    return {
        "payload_bytes": payload_bytes,
        "payload_bits": payload_bits,
        "total_bits": total_bits,
        "frame_samples": total_samples,
        "duration_seconds": duration,
        "raw_bit_rate": config.bit_rate,
        "payload_rate": payload_rate
    }


def save_wav(
    waveform: np.ndarray,
    filename: str,
    config: ModemConfig
):

    waveform = np.asarray(waveform)

    if not np.all(np.isfinite(waveform)):
        raise ValueError("Waveform contains invalid samples.")

    if np.max(np.abs(waveform), initial=0) > 1.0 + 1e-12:
        raise ValueError("Waveform exceeds WAV PCM range.")

    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pcm = np.rint(
        waveform * 32767
    ).astype(np.int16)

    wavfile.write(
        str(output_path),
        config.fs,
        pcm
    )
