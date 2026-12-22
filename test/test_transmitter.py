
import numpy as np

from acoustic_modem.config import ModemConfig
from acoustic_modem.encoding import ascii_to_bits, bits_to_ascii
from acoustic_modem.transmitter import (
    modulate_bits,
    build_transmission,
)


def test_default_configuration():

    config = ModemConfig()

    assert config.samples_per_symbol == 320
    assert config.bit_rate == 50


def test_ascii_encoding():

    bits = ascii_to_bits("A")

    expected = np.array(
        [0, 1, 0, 0, 0, 0, 0, 1]
    )

    np.testing.assert_array_equal(bits, expected)

    assert bits_to_ascii(bits) == "A"


def test_frame_length():

    config = ModemConfig()

    frame_bits, payload_bits, waveform = (
        build_transmission("A", config)
    )

    assert len(payload_bits) == 8
    assert len(frame_bits) == 40
    assert len(waveform) == 12800


def test_phase_reset():

    config = ModemConfig()

    bits = np.array([0, 1])

    waveform = modulate_bits(bits, config)

    N = config.samples_per_symbol

    n = np.arange(N)

    expected_second_symbol = np.cos(
        2 * np.pi * config.f1 * n / config.fs
    )

    np.testing.assert_allclose(
        waveform[N:],
        expected_second_symbol
    )
