import os
import pytest
from cvat_harness.config import load_config

CFG = os.path.join(os.path.dirname(__file__), "..", "configs", "example_org.yaml")


@pytest.fixture
def cfg():
    return load_config(CFG)
