
import numpy as np

from acoustic_modem.config import ModemConfig

from acoustic_modem.transmitter import build_transmission

from acoustic_modem.synchronization import (
    generate_preamble_waveform,
    insert_frame,
    estimate_frame_start,
    extract_frame
)


def test_preamble_generation():

    config = ModemConfig()

    preamble = generate_preamble_waveform(config)

    expected_length = (
        len(config.preamble_bits)
        * config.samples_per_symbol
    )

    assert len(preamble) == expected_length


def test_frame_start_estimation():

    config = ModemConfig()

    message = "Armin"

    _, _, frame = build_transmission(
        message,
        config
    )

    preamble = generate_preamble_waveform(config)

    rng = np.random.default_rng(42)

    received, true_start = insert_frame(
        frame,
        config,
        rng
    )

    estimated_start, _ = estimate_frame_start(
        received,
        preamble
    )

    assert estimated_start == true_start


def test_frame_extraction():

    config = ModemConfig()

    message = "Armin"

    _, _, frame = build_transmission(
        message,
        config
    )

    received, true_start = insert_frame(
        frame,
        config,
        np.random.default_rng(42)
    )

    extracted = extract_frame(
        received,
        true_start,
        len(frame)
    )

    np.testing.assert_allclose(
        extracted,
        frame,
        atol=1e-10
    )


def test_extraction_with_negative_start():

    received = np.arange(10)

    extracted = extract_frame(
        received,
        -3,
        10
    )

    expected = np.array([
        0, 0, 0, 0, 1, 2, 3, 4, 5, 6
    ])

    np.testing.assert_array_equal(
        extracted,
        expected
    )
