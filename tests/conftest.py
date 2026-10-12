"""Shared device selection for small software tests."""

import os

import pytest
import torch


@pytest.fixture(scope="session")
def test_device():
    device = torch.device(os.environ.get("FG_TEST_DEVICE", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.fail("FG_TEST_DEVICE requests CUDA, but CUDA is unavailable.")
    return device


@pytest.fixture(autouse=True)
def _bind_class_device(request, test_device):
    if request.cls is not None:
        request.cls.device = test_device
