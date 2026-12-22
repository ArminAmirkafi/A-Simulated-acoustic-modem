
import numpy as np

from scipy.signal import correlate

from .config import ModemConfig
from .transmitter import modulate_bits


def generate_preamble_waveform(
    config: ModemConfig
) -> np.ndarray:
    """
    Generate the BFSK waveform of the known preamble.
    """

    preamble_bits = np.array(
        [int(bit) for bit in config.preamble_bits],
        dtype=np.uint8
    )

    return modulate_bits(preamble_bits, config)


def insert_frame(
    frame: np.ndarray,
    config: ModemConfig,
    rng=None
):
    """
    Insert a frame at a uniformly random integer delay
    in the range [0, 5N].

    Returns the received buffer and the true delay.
    The true delay is for simulation evaluation only.
    """

    frame = np.asarray(frame, dtype=np.float64)

    N = config.samples_per_symbol

    F = len(frame)

    buffer_length = F + 6 * N + 48

    if rng is None:
        rng = np.random.default_rng()

    delay = int(rng.integers(0, 5 * N + 1))

    received = np.zeros(
        buffer_length,
        dtype=np.float64
    )

    received[delay:delay + F] = frame

    return received, delay


def estimate_frame_start(
    received: np.ndarray,
    preamble_waveform: np.ndarray
):
    """
    Estimate frame start using cross-correlation.

    The receiver receives no information about the
    true frame start.
    """

    received = np.asarray(received, dtype=np.float64)

    preamble_waveform = np.asarray(
        preamble_waveform,
        dtype=np.float64
    )

    if received.ndim != 1 or preamble_waveform.ndim != 1:
        raise ValueError("Signals must be one-dimensional.")

    if len(preamble_waveform) == 0:
        raise ValueError("Preamble template cannot be empty.")

    if len(received) < len(preamble_waveform):
        raise ValueError("Received buffer is too short.")

    if not np.all(np.isfinite(received)):
        raise ValueError("Received signal contains invalid values.")

    if not np.all(np.isfinite(preamble_waveform)):
        raise ValueError("Preamble contains invalid values.")

    # Valid cross-correlation.
    correlation = correlate(
        received,
        preamble_waveform,
        mode="valid",
        method="fft"
    )

    # Find the strongest correlation peak.
    estimated_start = int(
        np.argmax(np.abs(correlation))
    )

    return estimated_start, correlation


def extract_frame(
    received: np.ndarray,
    start: int,
    frame_length: int
) -> np.ndarray:
    """
    Extract a fixed-length frame.
    Missing samples outside the buffer are zero-padded.
    """

    received = np.asarray(received)

    if received.ndim != 1:
        raise ValueError("Received signal must be one-dimensional.")

    if frame_length <= 0:
        raise ValueError("Frame length must be positive.")

    if not isinstance(start, (int, np.integer)):
        raise ValueError("Start position must be an integer.")

    frame = np.zeros(
        frame_length,
        dtype=received.dtype
    )

    source_start = max(0, start)
    source_end = min(len(received), start + frame_length)

    if source_end > source_start:

        destination_start = source_start - start
        destination_end = destination_start + (
            source_end - source_start
        )

        frame[destination_start:destination_end] = (
            received[source_start:source_end]
        )

    return frame
