# tests/test_black_scholes.py
import pytest
import numpy as np
from src.models.black_scholes import BlackScholes

class TestBlackScholes:
    def test_price_and_greeks_call(self):
        """Test BSM calculation for call option"""
        results = BlackScholes.price_and_greeks(
            s=100.0, k=105.0, r=0.02, q=0.01, 
            sigma=0.2, tau_years=0.25, right='C'
        )
        
        assert 'price' in results
        assert 'delta' in results
        assert 'gamma' in results
        assert 'theta' in results
        assert 'vega' in results
        assert 'rho' in results
        assert 'p_itm' in results
        
        # Basic sanity checks
        assert results['price'] > 0
        assert 0 <= results['delta'] <= 1  # Call delta range
        assert results['gamma'] > 0
        assert results['theta'] < 0  # Negative theta for time decay
        assert results['vega'] > 0
        assert 0 <= results['p_itm'] <= 1

    def test_price_and_greeks_put(self):
        """Test BSM calculation for put option"""
        results = BlackScholes.price_and_greeks(
            s=100.0, k=105.0, r=0.02, q=0.01,
            sigma=0.2, tau_years=0.25, right='P'
        )
        
        assert results['price'] > 0
        assert -1 <= results['delta'] <= 0  # Put delta range
        assert results['gamma'] > 0
        assert results['theta'] < 0

    def test_expired_option(self):
        """Test expired option returns intrinsic value"""
        results = BlackScholes.price_and_greeks(
            s=100.0, k=95.0, r=0.02, q=0.01,
            sigma=0.2, tau_years=0.0, right='C'
        )
        
        # ITM call should have positive intrinsic value
        assert results['price'] == 5.0  # 100 - 95
        assert results['delta'] == 1.0
        assert results['gamma'] == 0.0
        assert results['theta'] == 0.0

    def test_implied_volatility(self):
        """Test implied volatility calculation"""
        # Calculate theoretical price with known volatility
        known_vol = 0.25
        results = BlackScholes.price_and_greeks(
            s=100.0, k=105.0, r=0.02, q=0.01,
            sigma=known_vol, tau_years=0.25, right='C'
        )
        theoretical_price = results['price']
        
        # Recover implied volatility
        implied_vol = BlackScholes.calculate_implied_vol(
            s=100.0, k=105.0, r=0.02, q=0.01,
            market_price=theoretical_price, tau_years=0.25, right='C'
        )
        
        # Should be close to original volatility
        assert abs(implied_vol - known_vol) < 0.01

    def test_put_call_parity(self):
        """Test put-call parity relationship"""
        s, k, r, q, sigma, tau = 100.0, 105.0, 0.02, 0.01, 0.2, 0.25
        
        call_results = BlackScholes.price_and_greeks(s, k, r, q, sigma, tau, 'C')
        put_results = BlackScholes.price_and_greeks(s, k, r, q, sigma, tau, 'P')
        
        # Put-call parity: C - P = S*exp(-qT) - K*exp(-rT)
        put_call_diff = call_results['price'] - put_results['price']
        expected_diff = s * np.exp(-q * tau) - k * np.exp(-r * tau)
        
        assert abs(put_call_diff - expected_diff) < 0.01

if __name__ == "__main__":
    pytest.main([__file__, "-v"])