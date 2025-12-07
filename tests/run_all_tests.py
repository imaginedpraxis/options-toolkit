# tests/run_all_tests.py
#!/usr/bin/env python3
"""
Test runner script - runs all tests in the correct order
"""
import subprocess
import sys
import os

def run_tests():
    """Run all tests in logical order"""
    test_modules = [
        'test_black_scholes.py',
        'test_gbm.py', 
        'test_dao.py',
        'test_free_api.py',
        'test_rank.py',
        'test_report_writer.py',
        'test_smoke_pipeline.py'
    ]
    
    print("🚀 Running Volatility Harvest Test Suite")
    print("=" * 50)
    
    all_passed = True
    
    for test_module in test_modules:
        print(f"\n📋 Running {test_module}...")
        result = subprocess.run([
            sys.executable, '-m', 'pytest', 
            f'tests/{test_module}', '-v'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ {test_module} - PASSED")
        else:
            print(f"❌ {test_module} - FAILED")
            print(result.stdout)
            print(result.stderr)
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 ALL TESTS PASSED! System is ready.")
    else:
        print("💥 SOME TESTS FAILED! Check the output above.")
        sys.exit(1)

if __name__ == "__main__":
    # Make sure we're in the right directory
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_tests()