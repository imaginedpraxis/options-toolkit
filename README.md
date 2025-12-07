# Volatility Harvest - Minimal Options Toolkit

A professional-grade options analysis pipeline for systematic volatility harvesting. Fetches market data, estimates GBM parameters, calculates BSM Greeks, ranks contracts, and generates BUY/SELL signals.

## 🎯 Philosophy

**Minimal & Focused**: No feature creep, no complex frameworks, no dashboards. Just the essential components for systematic options analysis in a single run script.

**Production Ready**: Proper error handling, logging, database persistence, and configurable parameters.

**Quantitative Foundation**: Geometric Brownian Motion estimation from historical data, Black-Scholes-Merton pricing with dividends, multi-factor ranking.

## 🚀 Quick Start

### 1. Installation

```bash
# Clone and setup
git clone <repository>
cd vol-harvest

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Setup directories
mkdir -p db reports logs data
cp .env.example .env