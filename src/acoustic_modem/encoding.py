
import numpy as np


def ascii_to_bits(text: str) -> np.ndarray:

    try:
        encoded = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("Only ASCII text is supported.") from exc

    byte_array = np.frombuffer(encoded, dtype=np.uint8)

    bits = np.unpackbits(byte_array, bitorder="big")

    return bits


def bits_to_ascii(bits: np.ndarray) -> str:

    bits = np.asarray(bits)

    if bits.ndim != 1:
        raise ValueError("Bits must be a one-dimensional array.")

    if len(bits) % 8 != 0:
        raise ValueError("Bit length must be divisible by 8.")

    if not np.all(np.isin(bits, [0, 1])):
        raise ValueError("Bits must contain only 0 and 1.")

    byte_array = np.packbits(
        bits.astype(np.uint8),
        bitorder="big"
    )

    return byte_array.tobytes().decode("ascii")


def build_frame_bits(
    text: str,
    preamble_bits: str
):

    payload_bits = ascii_to_bits(text)

    preamble = np.array(
        [int(bit) for bit in preamble_bits],
        dtype=np.uint8
    )

    frame_bits = np.concatenate(
        (preamble, payload_bits)
    )

    return frame_bits, payload_bits
