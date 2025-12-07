# tests/test_report_writer.py (fixed)
import pytest
import pandas as pd
import tempfile
import os
from src.report.writer import ReportWriter

class TestReportWriter:
    @pytest.fixture
    def sample_ranked_contracts(self):
        """Create sample ranked contracts for testing"""
        return [
            {
                'symbol': 'SPY', 'expiry': '2024-02-16', 'strike': 455.0, 'right': 'C',
                'bid': 1.80, 'ask': 1.90, 'theta': -0.083, 'delta': 0.234, 
                'p_itm': 0.123, 'score': 0.891, 'signal': 'BUY',
                'signal_reason': 'High theta + favorable Greeks'
            },
            {
                'symbol': 'SPY', 'expiry': '2024-02-16', 'strike': 450.0, 'right': 'C',
                'bid': 3.20, 'ask': 3.30, 'theta': -0.095, 'delta': 0.412,
                'p_itm': 0.287, 'score': 0.812, 'signal': 'SELL', 
                'signal_reason': 'High theta + favorable Greeks'
            },
        ]

    def test_write_report(self, sample_ranked_contracts, tmp_path):
        """Test report writing functionality - FIXED"""
        # Use the tmp_path provided by pytest
        writer = ReportWriter(reports_dir=str(tmp_path))
        
        csv_path, console_table = writer.write(run_id=1, rows=sample_ranked_contracts)
        
        # Check CSV file was created
        assert os.path.exists(csv_path)
        assert csv_path.endswith('.csv')
        
        # Check CSV content
        df = pd.read_csv(csv_path)
        assert len(df) == len(sample_ranked_contracts)
        assert 'symbol' in df.columns
        
        # Check console table is generated
        assert isinstance(console_table, str)
        assert 'SPY' in console_table

    def test_empty_report(self, tmp_path):
        """Test report writing with empty data"""
        writer = ReportWriter(reports_dir=str(tmp_path))
        
        csv_path, console_table = writer.write(run_id=1, rows=[])
        
        # No CSV should be created for empty data
        assert csv_path == ""
        assert "No contracts to report" in console_table

    def test_report_columns(self, sample_ranked_contracts, tmp_path):
        """Test that report includes all required columns - FIXED"""
        writer = ReportWriter(reports_dir=str(tmp_path))
        
        csv_path, console_table = writer.write(run_id=1, rows=sample_ranked_contracts)
        
        df = pd.read_csv(csv_path)
        
        # Check essential columns are present
        essential_columns = ['symbol', 'expiry', 'strike', 'right', 'score', 'signal']
        for col in essential_columns:
            assert col in df.columns

    def test_console_formatting(self, sample_ranked_contracts, tmp_path):
        """Test console table formatting - FIXED"""
        writer = ReportWriter(reports_dir=str(tmp_path))
        
        csv_path, console_table = writer.write(run_id=1, rows=sample_ranked_contracts)
        
        # Check table includes key information
        assert 'SPY' in console_table
        assert 'signal' in console_table