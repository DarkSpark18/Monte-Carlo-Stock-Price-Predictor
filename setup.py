"""
Setup configuration for Monte Carlo Stock Predictor.
Allows the project to be installed as a package via:
    pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="monte-carlo-stock-predictor",
    version="1.0.0",
    description="Monte Carlo simulation framework for stock price prediction "
                "with ML-enhanced volatility modelling",
    author="Monte Carlo Stock Predictor",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    include_package_data=True,
    package_data={
        "": ["configs/*.yaml"],
    },
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "tensorflow",
        "scikit-learn",
        "xgboost",
        "yfinance",
        "statsmodels",
        "arch",
        "plotly",
        "streamlit",
        "streamlit-option-menu",
        "pandas-ta",
        "pyyaml",
        "python-dotenv",
        "joblib",
        "loguru",
        "pydantic",
        "tqdm",
    ],
    extras_require={
        "dev": ["pytest", "pytest-cov", "black", "flake8", "mypy", "isort"],
        "notebook": ["jupyter", "notebook", "ipykernel", "ipywidgets"],
    },
    entry_points={
        "console_scripts": [
            "mc-train=scripts.train_models:main",
            "mc-backtest=scripts.run_backtest:main",
            "mc-report=scripts.generate_report:main",
        ],
    },
)