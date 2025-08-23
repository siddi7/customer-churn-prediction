"""
Pytest configuration and test fixtures.
"""

import pytest
import os
import sys
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

# Test configuration
@pytest.fixture(scope="session")
def test_config():
    """Test configuration fixture."""
    return {
        "test_data_size": 100,
        "random_seed": 42,
        "temp_dir": "temp_test_outputs"
    }

@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment."""
    # Set environment variables for testing
    os.environ["ENVIRONMENT"] = "test"
    os.environ["LOG_LEVEL"] = "WARNING"
    os.environ["MLFLOW_TRACKING_URI"] = "file:./test_mlruns"
    
    yield
    
    # Cleanup after tests
    if "ENVIRONMENT" in os.environ:
        del os.environ["ENVIRONMENT"]

# Pytest markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )