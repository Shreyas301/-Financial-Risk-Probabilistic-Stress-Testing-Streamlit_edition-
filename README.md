# FinRisk | Probabilistic Stress Testing & Portfolio Optimization

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A high-fidelity Financial Risk Management dashboard built to simulate market volatility, assess credit risk under Basel III frameworks, and implement algorithmic weight rebalancing to minimize tail-risk exposure.



## 🚀 Overview

This project provides an end-to-end analytical pipeline for quantitative risk management. By combining Monte Carlo simulations with Modern Portfolio Theory (MPT), the application identifies vulnerabilities in multi-asset portfolios and suggests automated rebalancing strategies to achieve a **15% reduction in Value at Risk (VaR)**.

### Key Features
- **Market Risk Engine:** Calculates Parametric, Historical, and Monte Carlo VaR (up to 50,000 simulations).
- **Credit Risk Modeling:** Implements the Vasicek Model for Expected/Unexpected Loss and Risk-Weighted Assets (RWA).
- **Macro Stress Testing:** Simulates portfolio performance against historical "Black Swan" events (2008 GFC, COVID-19, Rate Shocks).
- **Algorithmic Rebalancing:** Uses Mean-Variance optimization to dynamically adjust weights and reduce tail-risk.

---

## 🛠️ Technical Architecture

### 1. Data Generation (Cholesky Decomposition)
Instead of relying on static datasets, the engine generates synthetic, correlated market data. By applying **Cholesky Decomposition** to a covariance matrix, the simulation ensures that asset movements (Equity, FX, Commodities, etc.) respect real-world interdependencies.



### 2. Risk Metrics
- **VaR (Value at Risk):** Quantifies the maximum potential loss at 95%, 99%, or 99.9% confidence levels.
- **CVaR (Conditional VaR):** Also known as Expected Shortfall, analyzing the average loss in the worst-case scenarios beyond the VaR threshold.
- **Basel III Compliance:** Evaluates Credit Risk via Probability of Default (PD) and Loss Given Default (LGD) sensitivity analysis.

---

## 💻 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/FinRisk-Stress-Testing.git](https://github.com/your-username/FinRisk-Stress-Testing.git)
   cd FinRisk-Stress-Testing
