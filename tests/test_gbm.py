# tests/test_gbm.py
import pytest
import numpy as np
import pandas as pd
from datetime import date
from src.models.gbm import GBMEstimator
from src.persist.dao import Dao

class TestGBMEstimator:
    def test_estimate_from_db(self, temp_db):
        """Test GBM parameter estimation from database"""
        # Setup database with historical data
        dao = Dao(temp_db)
        
        # Create mock historical data
        historical_data = [
            (date(2024, 1, 1), 100.0, 101.0, 99.0, 100.5, 1000000),
            (date(2024, 1, 2), 100.5, 102.0, 100.0, 101.0, 1200000),
            (date(2024, 1, 3), 101.0, 103.0, 100.5, 102.0, 1100000),
            (date(2024, 1, 4), 102.0, 104.0, 101.5, 103.0, 1300000),
            (date(2024, 1, 5), 103.0, 105.0, 102.5, 104.0, 1400000),
        ]
        dao.insert_historical_spot_bulk('SPY', historical_data)
        
        # Estimate parameters
        mu, sigma = GBMEstimator.estimate_from_db(dao, 'SPY', lookback_days=5)
        
        assert isinstance(mu, float)
        assert isinstance(sigma, float)
        assert sigma > 0  # Volatility should be positive
        
        # With upward trending data, mu should be positive
        assert mu > 0

    def test_estimate_insufficient_data(self, temp_db):
        """Test GBM estimation with insufficient data"""
        dao = Dao(temp_db)
        
        # No data in database
        mu, sigma = GBMEstimator.estimate_from_db(dao, 'SPY')
        
        # Should return defaults
        assert mu == 0.05
        assert sigma == 0.20

    def test_simulate_path(self):
        """Test GBM path simulation"""
        s0, mu, sigma, days, n_paths = 100.0, 0.08, 0.2, 30, 1000
        
        paths = GBMEstimator.simulate_path(s0, mu, sigma, days, n_paths, seed=42)
        
        # Check shape
        assert paths.shape == (n_paths, days + 1)
        
        # All paths start at s0
        assert np.allclose(paths[:, 0], s0)
        
        # No negative prices
        assert np.all(paths >= 0)
        
        # Test reproducibility with same seed
        paths2 = GBMEstimator.simulate_path(s0, mu, sigma, days, n_paths, seed=42)
        assert np.allclose(paths, paths2)

    def test_simulate_path_statistics(self):
        """Test GBM simulation statistics"""
        s0, mu, sigma, days, n_paths = 100.0, 0.08, 0.2, 252, 10000
        
        paths = GBMEstimator.simulate_path(s0, mu, sigma, days, n_paths, seed=42)
        final_prices = paths[:, -1]
        
        # Check mean and volatility are reasonable
        annual_return = (np.mean(final_prices) / s0 - 1) * (252 / days)
        assert abs(annual_return - mu) < 0.05  # Within 5% of expected
        
        # Log returns volatility
        log_returns = np.log(final_prices / s0)
        realized_vol = np.std(log_returns) * np.sqrt(252 / days)
        assert abs(realized_vol - sigma) < 0.05  # Within 5% of expected

if __name__ == "__main__":
    pytest.main([__file__, "-v"])