# tests/test_smoke_pipeline.py
import pytest
import tempfile
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

class TestSmokePipeline:
    def test_complete_pipeline_smoke(self):
        """Smoke test for the complete pipeline"""
        import src.config
        from src.persist.dao import Dao
        from src.fetch.free_api import FreeApiFetcher
        from src.models.gbm import GBMEstimator
        from src.models.black_scholes import BlackScholes
        from src.logic.rank import OptionRanker
        from src.report.writer import ReportWriter
        
        # Use temporary database
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            temp_db = f.name
        
        try:
            # Mock configuration
            src.config.DB_PATH = temp_db
            src.config.FREE_API_KEY = 'demo'  # Use mock data
            
            # Initialize components
            dao = Dao(src.config.DB_PATH)
            fetcher = FreeApiFetcher()
            ranker = OptionRanker()
            writer = ReportWriter()
            
            # Start a run
            run_id = dao.start_run()
            assert isinstance(run_id, int)
            
            # Fetch spot prices
            symbols = ['SPY']
            spot_prices = fetcher.get_spot(symbols)
            assert 'SPY' in spot_prices
            assert spot_prices['SPY'] > 0
            
            # Store spot prices
            for symbol, price in spot_prices.items():
                dao.upsert_spot(symbol, price, run_id)
            
            # Fetch option chain
            chain = fetcher.get_option_chain('SPY', min_dte=30, max_dte=60)
            assert len(chain) > 0
            
            # Store chain data
            chain_tuples = []
            for contract in chain:
                chain_tuples.append((
                    contract['expiry'],
                    contract['strike'],
                    contract['right'],
                    contract.get('bid', 0),
                    contract.get('ask', 0),
                    contract.get('last', 0),
                    contract.get('volume', 0),
                    contract.get('open_interest', 0),
                    contract.get('implied_vol', 0)
                ))
            dao.insert_chain_bulk(run_id, 'SPY', chain_tuples)
            
            # Estimate GBM parameters
            mu, sigma = GBMEstimator.estimate_from_db(dao, 'SPY')
            assert isinstance(mu, float)
            assert isinstance(sigma, float)
            assert sigma > 0
            
            # Calculate Greeks for a sample contract
            if chain:
                sample_contract = chain[0]
                spot_price = spot_prices['SPY']
                
                greeks = BlackScholes.price_and_greeks(
                    s=spot_price,
                    k=sample_contract['strike'],
                    r=0.02,
                    q=0.01,
                    sigma=sigma,
                    tau_years=0.25,
                    right=sample_contract['right']
                )
                
                assert 'price' in greeks
                assert 'delta' in greeks
            
            # Rank contracts
            ranked = ranker.score_and_signal(chain, top_n=5)
            assert isinstance(ranked, list)
            
            # Generate report
            csv_path, console_table = writer.write(run_id, ranked)
            
            if ranked:
                assert os.path.exists(csv_path)
            assert isinstance(console_table, str)
            
            print("✅ Smoke test passed! All components work together.")
            
        except Exception as e:
            pytest.fail(f"Smoke test failed: {e}")
        finally:
            # Cleanup
            if os.path.exists(temp_db):
                os.unlink(temp_db)

    def test_minimal_viable_run(self):
        """Test the absolute minimum viable run"""
        import src.main
        
        # This should run without crashing
        # We're just testing that imports work and basic structure is sound
        assert hasattr(src.main, 'OptionsPipeline')
        assert hasattr(src.main, 'main')

if __name__ == "__main__":
    pytest.main([__file__, "-v"])