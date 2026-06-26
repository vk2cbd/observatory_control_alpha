from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from observatory_control.interferometer.gui import (
    BACKEND_CRASH_LOG_PATH,
    CALIBRATION_CSV_FIELDS,
    append_csv_row,
    apply_display_fringe_stop,
    apply_target_display_rounding,
    estimate_phase_rate_deg_s,
    estimate_source_calibration,
    format_backend_stopped_message,
    format_ra_hours,
    format_fringe_model_status,
    format_runtime_status_text,
    format_status_text,
    format_stopped_phase_label,
    format_visibility_status,
    fringe_reset_signature,
    parse_ra_hours_text,
    resolve_automatic_target_coordinates,
    runtime_configs_match,
    validate_calibration_run_inputs,
)
from observatory_control.interferometer.sources import ObservationConfig, sky_frequencies_hz


def test_parse_ra_hours_accepts_hms_and_decimal_hours() -> None:
    assert parse_ra_hours_text("04:31:39.6") == pytest.approx(4.527667, abs=1e-6)
    assert parse_ra_hours_text("4.527667") == pytest.approx(4.527667, abs=1e-6)


def test_format_ra_hours_returns_hms_display() -> None:
    assert format_ra_hours(67.9186 / 15.0) == "04:31:40.5"


def test_parse_ra_hours_rejects_degree_like_value() -> None:
    with pytest.raises(ValueError):
        parse_ra_hours_text("67.9186")


def test_readout_formatters_keep_stable_line_counts() -> None:
    assert len(format_status_text("Ready").splitlines()) == 4
    assert len(format_runtime_status_text("Averaging stable.", {}).splitlines()) == 4
    assert len(format_visibility_status(None).splitlines()) == 4
    assert len(format_fringe_model_status(None, None, None).splitlines()) == 6

    b210_status = {
        "queued": 2,
        "chunks": 123,
        "dropped": 0,
        "reads": 4567,
        "processed": 4560,
        "active_bins": 2048,
        "active_averaging_blocks": 8196,
        "dropped_results": 0,
        "overflows": 0,
        "timeouts": 0,
    }
    runtime_lines = format_runtime_status_text("Averaging stable.", b210_status).splitlines()
    assert len(runtime_lines) == 4
    assert runtime_lines[1].startswith("B210 q 2")

    continuum = SimpleNamespace(
        visibility=1.0 + 2.0j,
        amplitude=2.236,
        phase_rad=1.107,
        snr=12.3,
    )
    model = SimpleNamespace(
        when_utc=datetime(2026, 5, 31, 0, 0, tzinfo=timezone.utc),
        delay_s=1e-9,
        phase_rad=0.5,
        phase_rate_rad_s=0.01,
    )
    assert len(format_visibility_status(continuum).splitlines()) == 4
    fringe_lines = format_fringe_model_status(
        model,
        continuum.visibility,
        1.0j,
        0.15,
    ).splitlines()
    assert len(fringe_lines) == 6
    assert fringe_lines[-1] == "Stopped phase +90.0 deg, rate +0.150 deg/s"


def test_backend_stopped_message_prefers_reported_error() -> None:
    assert (
        format_backend_stopped_message(1, {"error": "RuntimeError: B210 stream queue is empty."})
        == "RuntimeError: B210 stream queue is empty."
    )
    native_message = format_backend_stopped_message(-11, {})
    assert native_message.startswith("Backend process stopped unexpectedly with exit code -11.")
    assert str(BACKEND_CRASH_LOG_PATH) in native_message
    assert format_backend_stopped_message(None, {}) == "Backend process stopped unexpectedly."


def test_display_fringe_stop_uses_east_conj_west_sign() -> None:
    model = SimpleNamespace(phase_rad=0.75)
    raw_visibility = np.exp(-1j * model.phase_rad)

    stopped = apply_display_fringe_stop(raw_visibility, model)

    assert np.angle(stopped) == pytest.approx(0.0, abs=1e-12)


def test_source_calibration_estimates_total_instrument_terms() -> None:
    bins = 256
    sample_rate_hz = 2_000_000.0
    model_delay_s = 8.5e-9
    instrument_delay_s = 3.25e-9
    instrument_phase_rad = np.radians(-42.0)
    config = make_config(
        bandwidth_mhz=sample_rate_hz / 1_000_000.0,
        frequency_sideband="LO + IF",
    )
    offsets = np.fft.fftshift(np.fft.fftfreq(bins, d=1.0 / sample_rate_hz))
    sky_freqs = sky_frequencies_hz(config, offsets)
    sky_offsets = sky_freqs - config.observing_frequency_hz
    raw_cross = np.exp(
        -1j
        * (
            2.0 * np.pi * sky_freqs * model_delay_s
            + 2.0 * np.pi * sky_offsets * instrument_delay_s
            + instrument_phase_rad
        )
    )

    estimate = estimate_source_calibration(
        raw_cross,
        offsets,
        config,
        model_delay_s,
        edge_percent=0.0,
    )

    assert estimate.delay_ns == pytest.approx(instrument_delay_s * 1e9, abs=1e-9)
    assert estimate.phase_deg == pytest.approx(-42.0, abs=1e-9)
    assert estimate.fit_rms_deg < 1e-9
    assert estimate.bins_used == bins


def test_source_calibration_respects_low_sideband_delay_sign() -> None:
    bins = 256
    sample_rate_hz = 2_000_000.0
    model_delay_s = 8.5e-9
    instrument_delay_s = 3.25e-9
    config = make_config(
        bandwidth_mhz=sample_rate_hz / 1_000_000.0,
        frequency_sideband="LO - IF",
    )
    offsets = np.fft.fftshift(np.fft.fftfreq(bins, d=1.0 / sample_rate_hz))
    sky_freqs = sky_frequencies_hz(config, offsets)
    sky_offsets = sky_freqs - config.observing_frequency_hz
    raw_cross = np.exp(
        -1j
        * (
            2.0 * np.pi * sky_freqs * model_delay_s
            + 2.0 * np.pi * sky_offsets * instrument_delay_s
        )
    )

    estimate = estimate_source_calibration(
        raw_cross,
        offsets,
        config,
        model_delay_s,
        edge_percent=0.0,
    )

    assert estimate.delay_ns == pytest.approx(instrument_delay_s * 1e9, abs=1e-9)


def test_source_calibration_rejects_too_few_clean_bins() -> None:
    config = make_config()
    offsets = np.array([-1.0, 0.0, 1.0])
    raw_cross = np.ones(3, dtype=np.complex128)

    with pytest.raises(ValueError, match="at least"):
        estimate_source_calibration(
            raw_cross,
            offsets,
            config,
            model_delay_s=0.0,
            edge_percent=0.0,
        )


def test_validate_calibration_run_inputs_requires_positive_values() -> None:
    validate_calibration_run_inputs(
        {
            "calibration_duration_min": "30",
            "calibration_interval_s": "20",
            "calibration_output_path": "source_calibration.csv",
        }
    )

    with pytest.raises(ValueError, match="duration"):
        validate_calibration_run_inputs(
            {
                "calibration_duration_min": "0",
                "calibration_interval_s": "20",
                "calibration_output_path": "source_calibration.csv",
            }
        )


def test_append_csv_row_writes_header_and_row(tmp_path) -> None:
    path = tmp_path / "logs" / "calibration.csv"
    row = {field: "" for field in CALIBRATION_CSV_FIELDS}
    row["timestamp_utc"] = "2026-06-26T00:00:00+00:00"
    row["estimated_delay_ns"] = 1.25
    row["estimated_phase_deg"] = -42.0

    append_csv_row(path, CALIBRATION_CSV_FIELDS, row)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("timestamp_utc,elapsed_s,calibration_source")
    assert "2026-06-26T00:00:00+00:00" in lines[1]


def test_stopped_phase_rate_estimator_handles_unwrapped_ramp() -> None:
    times = np.linspace(0.0, 120.0, 25)
    phase_deg = -170.0 + 0.15 * times
    wrapped_phase_rad = np.radians(((phase_deg + 180.0) % 360.0) - 180.0)

    rate = estimate_phase_rate_deg_s(times, wrapped_phase_rad)

    assert rate == pytest.approx(0.15, abs=1e-12)
    assert format_stopped_phase_label(rate) == "Stopped phase (+0.150 deg/s)"
    assert format_stopped_phase_label(None) == "Stopped phase (-- deg/s)"


def test_automatic_target_coordinates_keep_full_precision_for_config() -> None:
    raw_inputs = {
        "observer_lat_deg": "-32.9283",
        "observer_lon_deg": "151.7817",
        "ra_hours": "00:00:00.0",
        "dec_deg": "0.0",
    }
    coords = resolve_automatic_target_coordinates(
        "Sun",
        raw_inputs,
        datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc),
    )

    display_inputs = apply_target_display_rounding(raw_inputs, coords)
    display_ra_deg = parse_ra_hours_text(display_inputs["ra_hours"]) * 15.0
    display_dec_deg = float(display_inputs["dec_deg"])

    assert coords is not None
    assert display_inputs["ra_hours"] == format_ra_hours(coords.ra_deg / 15.0)
    assert display_dec_deg == pytest.approx(coords.dec_deg, abs=0.00005)
    assert display_ra_deg != pytest.approx(coords.ra_deg, abs=1e-10)


def test_runtime_config_match_ignores_automatic_target_ephemeris_drift() -> None:
    base = make_config(ra_deg=70.0, dec_deg=22.0)
    drifted = make_config(ra_deg=70.01, dec_deg=22.01)

    assert runtime_configs_match(drifted, base, "Sun")
    assert not runtime_configs_match(drifted, base, "Manual RA/DEC")
    assert not runtime_configs_match(make_config(bandwidth_mhz=31.0), base, "Sun")


def test_fringe_reset_signature_detects_manual_target_change() -> None:
    base = make_config()

    assert fringe_reset_signature(base, "Manual RA/DEC", "B210 / SoapySDR") != (
        fringe_reset_signature(make_config(ra_deg=242.38), "Manual RA/DEC", "B210 / SoapySDR")
    )
    assert fringe_reset_signature(base, "Manual RA/DEC", "B210 / SoapySDR") != (
        fringe_reset_signature(make_config(dec_deg=-25.40), "Manual RA/DEC", "B210 / SoapySDR")
    )
    assert fringe_reset_signature(base, "Manual RA/DEC", "B210 / SoapySDR") == (
        fringe_reset_signature(make_config(bins=1024), "Manual RA/DEC", "B210 / SoapySDR")
    )


def test_fringe_reset_signature_ignores_automatic_moon_ephemeris_drift() -> None:
    base = make_config(ra_deg=242.38, dec_deg=-25.40)
    drifted = make_config(ra_deg=242.39, dec_deg=-25.41)

    assert fringe_reset_signature(base, "Moon", "B210 / SoapySDR") == (
        fringe_reset_signature(drifted, "Moon", "B210 / SoapySDR")
    )
    assert fringe_reset_signature(base, "Moon", "B210 / SoapySDR") != (
        fringe_reset_signature(drifted, "Manual RA/DEC", "B210 / SoapySDR")
    )
    assert fringe_reset_signature(base, "Moon", "B210 / SoapySDR") != (
        fringe_reset_signature(
            make_config(observer_lat_deg=-32.0),
            "Moon",
            "B210 / SoapySDR",
        )
    )


def make_config(**overrides) -> ObservationConfig:
    values = {
        "observing_frequency_mhz": 4800.0,
        "intermediate_frequency_mhz": 1150.0,
        "ra_deg": 83.6331,
        "dec_deg": 22.0145,
        "observer_lat_deg": -33.8688,
        "observer_lon_deg": 151.2093,
        "bandwidth_mhz": 30.72,
        "bins": 2048,
        "averaging_blocks": 8196,
    }
    values.update(overrides)
    return ObservationConfig(**values)

