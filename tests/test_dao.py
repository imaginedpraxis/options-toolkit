# tests/test_dao.py (fixed)
import pytest
import pandas as pd
from datetime import date, datetime
from src.persist.dao import Dao

class TestDao:
    def test_init_db(self, temp_db):
        """Test database initialization"""
        dao = Dao(temp_db)
        
        # Should create tables without errors
        dao.upsert_spot('SPY', 450.25)
        price = dao.latest_spot('SPY')
        assert price == 450.25

    def test_run_management(self, temp_db):
        """Test run tracking functionality"""
        dao = Dao(temp_db)
        
        run_id = dao.start_run()
        assert isinstance(run_id, int)

    def test_spot_operations(self, temp_db):
        """Test spot price operations"""
        dao = Dao(temp_db)
        
        # Test upsert
        dao.upsert_spot('SPY', 450.25, run_id=1)
        dao.upsert_spot('AAPL', 175.50, run_id=1)
        
        # Test latest retrieval
        spy_price = dao.latest_spot('SPY')
        aapl_price = dao.latest_spot('AAPL')
        
        assert spy_price == 450.25
        assert aapl_price == 175.50

    def test_historical_data(self, temp_db):
        """Test historical data operations"""
        dao = Dao(temp_db)
        
        historical_data = [
            (date(2024, 1, 1), 100.0, 101.0, 99.0, 100.5, 1000000),
            (date(2024, 1, 2), 100.5, 102.0, 100.0, 101.0, 1200000),
            (date(2024, 1, 3), 101.0, 103.0, 100.5, 102.0, 1100000),
        ]
        dao.insert_historical_spot_bulk('SPY', historical_data)
        
        # Test retrieval
        df = dao.read_historical('SPY', 3)
        assert len(df) == 3
        assert 'close' in df.columns
        assert df['close'].iloc[-1] == 102.0  # Last price

    def test_option_chain_operations(self, temp_db):
        """Test option chain operations"""
        dao = Dao(temp_db)
        run_id = dao.start_run()
        
        chain_data = [
            ('2024-02-16', 450.0, 'C', 5.25, 5.35, 5.30, 1000, 5000, 0.18),
            ('2024-02-16', 450.0, 'P', 4.75, 4.85, 4.80, 800, 4000, 0.19),
        ]
        dao.insert_chain_bulk(run_id, 'SPY', chain_data)
        
        # Test retrieval
        chain_df = dao.read_chain(run_id, 'SPY')
        assert len(chain_df) == 2
        assert 'strike' in chain_df.columns

    def test_greeks_operations(self, temp_db):
        """Test Greeks operations - FIXED"""
        dao = Dao(temp_db)
        run_id = dao.start_run()
        
        # First insert chain data, then Greeks
        chain_data = [
            ('2024-02-16', 450.0, 'C', 5.25, 5.35, 5.30, 1000, 5000, 0.18),
            ('2024-02-16', 450.0, 'P', 4.75, 4.85, 4.80, 800, 4000, 0.19),
        ]
        dao.insert_chain_bulk(run_id, 'SPY', chain_data)
        
        greeks_data = [
            ('SPY', '2024-02-16', 450.0, 'C', 5.20, 0.55, 0.02, -0.15, 0.12, 0.08, 0.18),
            ('SPY', '2024-02-16', 450.0, 'P', 4.80, -0.45, 0.02, -0.12, 0.11, -0.07, 0.19),
        ]
        dao.insert_greeks_bulk(run_id, greeks_data)
        
        # Test combined retrieval
        chain_with_greeks = dao.read_chain_with_greeks(run_id, 'SPY')
        assert len(chain_with_greeks) == 2
        assert 'delta' in chain_with_greeks.columns

    def test_empty_scenarios(self, temp_db):
        """Test edge cases with empty data"""
        dao = Dao(temp_db)
        
        # Test reading non-existent data
        df = dao.read_historical('NONEXISTENT', 10)
        assert df.empty
        
        price = dao.latest_spot('NONEXISTENT')
        assert price is None