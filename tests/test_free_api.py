# tests/test_free_api.py
import pytest
import pandas as pd
from unittest.mock import Mock, patch
from src.fetch.free_api import FreeApiFetcher

class TestFreeApiFetcher:
    def test_get_spot_mock(self):
        """Test spot price fetching with mock data"""
        fetcher = FreeApiFetcher(api_key='demo')  # Use mock mode
        
        symbols = ['SPY', 'AAPL', 'QQQ']
        prices = fetcher.get_spot(symbols)
        
        assert len(prices) == 3
        for symbol in symbols:
            assert symbol in prices
            assert isinstance(prices[symbol], float)
            assert prices[symbol] > 0

    @patch('src.fetch.free_api.requests.Session.get')
    def test_get_spot_real_api(self, mock_get):
        """Test spot price fetching with mocked API response"""
        fetcher = FreeApiFetcher(api_key='test_key')
        
        # Mock API response
        mock_response = Mock()
        mock_response.json.return_value = {
            'Global Quote': {
                '05. price': '450.25'
            }
        }
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        prices = fetcher.get_spot(['SPY'])
        
        assert prices['SPY'] == 450.25
        mock_get.assert_called_once()

    def test_get_option_chain_mock(self):
        """Test option chain fetching with mock data"""
        fetcher = FreeApiFetcher(api_key='demo')
        
        chain = fetcher.get_option_chain('SPY', min_dte=7, max_dte=30)
        
        assert len(chain) > 0
        contract = chain[0]
        
        required_fields = ['symbol', 'expiry', 'strike', 'right', 'bid', 'ask']
        for field in required_fields:
            assert field in contract
        
        # Check DTE filtering
        for contract in chain:
            assert 7 <= contract['dte'] <= 30

    def test_csv_fallback(self, tmp_path):
        """Test CSV fallback functionality"""
        # Create test CSV file
        csv_data = """symbol,expiry,strike,right,bid,ask,last,volume,open_interest,implied_vol
SPY,2024-02-16,450.00,C,5.25,5.35,5.30,1000,5000,0.18
SPY,2024-02-16,455.00,C,3.20,3.30,3.25,800,4000,0.17"""
        
        csv_file = tmp_path / "SPY_options.csv"
        csv_file.write_text(csv_data)
        
        fetcher = FreeApiFetcher()
        
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('pandas.read_csv') as mock_read:
                mock_read.return_value = pd.read_csv(csv_file)
                
                chain = fetcher.get_option_chain('SPY', min_dte=0, max_dte=60)
                
                # Should use CSV data
                mock_read.assert_called_once()

    def test_dte_filtering(self):
        """Test days-to-expiration filtering"""
        fetcher = FreeApiFetcher(api_key='demo')
        
        # Test different DTE ranges
        chain_short = fetcher.get_option_chain('SPY', min_dte=7, max_dte=30)
        chain_long = fetcher.get_option_chain('SPY', min_dte=30, max_dte=90)
        
        # Both should have contracts
        assert len(chain_short) > 0
        assert len(chain_long) > 0
        
        # Verify DTE ranges
        for contract in chain_short:
            assert 7 <= contract['dte'] <= 30
        
        for contract in chain_long:
            assert 30 <= contract['dte'] <= 90

    def test_error_handling(self):
        """Test error handling in API calls"""
        fetcher = FreeApiFetcher(api_key='demo')
        
        # Should handle errors gracefully and return mock data
        with patch('src.fetch.free_api.requests.Session.get') as mock_get:
            mock_get.side_effect = Exception("API Error")
            
            prices = fetcher.get_spot(['SPY'])
            
            # Should return mock data even on error
            assert 'SPY' in prices
            assert prices['SPY'] > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])   