"""Tests for Pydantic prediction contracts (no pandera needed)."""

import pytest

from schemas.prediction import PredictRequest, PredictResponse


def _valid_window():
    return [[0.1] for _ in range(168)]


def test_predict_request_valid():
    req = PredictRequest(series_id="T1", input_window=_valid_window())
    assert req.series_id == "T1"


def test_predict_request_wrong_rows():
    with pytest.raises(Exception):
        PredictRequest(series_id="T1", input_window=[[0.1] for _ in range(167)])


def test_predict_request_wrong_row_width():
    bad = [[0.1, 0.2] for _ in range(168)]
    with pytest.raises(Exception):
        PredictRequest(series_id="T1", input_window=bad)


def test_predict_request_empty_series_id():
    with pytest.raises(Exception):
        PredictRequest(series_id="", input_window=_valid_window())


def test_predict_response_valid():
    resp = PredictResponse(series_id="T1", forecast=[0.0] * 24)
    assert resp.horizon == 24
    assert len(resp.forecast) == 24


def test_predict_response_wrong_horizon():
    with pytest.raises(Exception):
        PredictResponse(series_id="T1", forecast=[0.0] * 23)