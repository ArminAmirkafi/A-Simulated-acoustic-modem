
import numpy as np

from .config import ModemConfig
from .detection import detect_bits
from .encoding import bits_to_ascii


def receive_frame(
    waveform: np.ndarray,
    config: ModemConfig
) -> dict:
    """
    Receive and decode a complete BFSK frame.

    Assumptions:
    - Ideal channel.
    - Known symbol timing.
    - No noise or interference.
    - One known preamble at the beginning.
    """

    detected_bits, energies = detect_bits(
        waveform,
        config
    )

    preamble = np.array(
        [int(bit) for bit in config.preamble_bits],
        dtype=np.uint8
    )

    preamble_length = len(preamble)

    if len(detected_bits) <= preamble_length:
        raise ValueError("Frame does not contain a payload.")

    # Extract payload after the preamble.
    payload_bits = detected_bits[preamble_length:]

    if len(payload_bits) % 8 != 0:
        raise ValueError(
            "Payload length must be divisible by 8."
        )

    # Convert detected bits back to ASCII.
    decoded_text = bits_to_ascii(payload_bits)

    # Measure preamble detection errors.
    preamble_errors = np.count_nonzero(
        detected_bits[:preamble_length] != preamble
    )

    return {
        "text": decoded_text,
        "detected_bits": detected_bits,
        "payload_bits": payload_bits,
        "energies": energies,
        "preamble_errors": int(preamble_errors)
    }
