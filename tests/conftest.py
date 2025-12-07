# tests/conftest.py
import pytest
import tempfile
import os
import sys
from pathlib import Path
import gc
import sqlite3

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

@pytest.fixture
def temp_db():
    """Create a temporary database for testing - Windows compatible"""
    fd, temp_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)  # Close the file descriptor immediately
    
    yield temp_path
    
    # Force cleanup for Windows
    if os.path.exists(temp_path):
        try:
            # Force garbage collection to close any SQLite connections
            gc.collect()
            os.unlink(temp_path)
        except PermissionError:
            # If we can't delete it, just leave it and print a warning
            print(f"Warning: Could not delete temporary file {temp_path}")

@pytest.fixture
def mock_spot_prices():
    """Mock spot prices for testing"""
    return {'SPY': 450.25, 'AAPL': 175.50, 'QQQ': 380.75}

@pytest.fixture
def mock_option_contract():
    """Mock option contract for testing"""
    return {
        'symbol': 'SPY',
        'expiry': '2024-02-16',
        'strike': 450.0,
        'right': 'C',
        'bid': 5.25,
        'ask': 5.35,
        'last': 5.30,
        'volume': 1000,
        'open_interest': 5000,
        'implied_vol': 0.18
    }