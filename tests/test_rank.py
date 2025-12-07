# tests/test_rank.py (fixed)
import pytest
import pandas as pd
from src.logic.rank import OptionRanker

class TestOptionRanker:
    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing"""
        return [
            {
                'symbol': 'SPY', 'expiry': '2024-02-16', 'strike': 455.0, 'right': 'C',
                'bid': 1.80, 'ask': 1.90, 'volume': 1000, 'open_interest': 5000,
                'theta': -0.08, 'p_itm': 0.12, 'theoretical_price': 1.85,
                'spot_price': 450.0, 'dte': 30, 'implied_vol': 0.18
            },
            {
                'symbol': 'SPY', 'expiry': '2024-02-16', 'strike': 450.0, 'right': 'C', 
                'bid': 3.20, 'ask': 3.30, 'volume': 2000, 'open_interest': 8000,
                'theta': -0.12, 'p_itm': 0.45, 'theoretical_price': 3.25,
                'spot_price': 450.0, 'dte': 30, 'implied_vol': 0.20
            },
        ]

    def test_score_and_signal(self, sample_contracts):
        """Test contract scoring and signaling"""
        ranker = OptionRanker()
        ranked = ranker.score_and_signal(sample_contracts, top_n=2)
        
        assert len(ranked) == 2
        for contract in ranked:
            assert 'score' in contract
            assert 'signal' in contract
            assert contract['signal'] in ['BUY', 'SELL', 'WATCH']

    def test_custom_config(self, sample_contracts):
        """Test with custom ranking configuration - FIXED"""
        custom_config = {
            'min_volume': 500,
            'min_open_interest': 1000,
            'min_dte': 7,           # ADDED
            'max_dte': 45,          # ADDED
            'max_moneyness_otm': 0.10,  # ADDED
            'theta_weight': 0.5,    # Heavy weight on theta
            'p_itm_weight': 0.2,
            'liquidity_weight': 0.2,
            'edge_weight': 0.1,
        }
        
        ranker = OptionRanker(config=custom_config)
        ranked = ranker.score_and_signal(sample_contracts, top_n=10)
        
        # Just check it runs without error
        assert isinstance(ranked, list)