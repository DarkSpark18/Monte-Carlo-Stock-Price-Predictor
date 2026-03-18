# Installation Guide

Complete guide to setting up the Monte Carlo Stock Predictor project.

---

## 📋 Prerequisites

- **Python 3.10 or higher** (3.11 recommended)
- **pip** (Python package manager)
- **Git** (for cloning the repository)
- **Virtual environment** tool (venv, conda, or virtualenv)

---

## 🚀 Quick Start (Recommended)

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd monte-carlo-stock-predictor
```

### 2. Create Virtual Environment
```bash
# Using venv (built-in)
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
# Minimal installation (core functionality)
pip install -r requirements-minimal.txt

# OR Full installation (includes dev tools)
pip install -r requirements.txt

# OR Development setup (minimal + dev tools)
pip install -r requirements-minimal.txt -r requirements-dev.txt
```

### 4. Verify Installation
```bash
python -c "import numpy, pandas, tensorflow, streamlit; print('✓ All core packages installed')"
```

### 5. Run the Application
```bash
streamlit run app.py
```

---

## 🐍 Alternative: Using Conda

### 1. Create Conda Environment
```bash
conda create -n monte-carlo python=3.11
conda activate monte-carlo
```

### 2. Install Dependencies
```bash
# Install core packages via conda (faster)
conda install numpy pandas scipy scikit-learn matplotlib seaborn jupyter -c conda-forge

# Install remaining packages via pip
pip install -r requirements-minimal.txt
```

---

## ⚠️ Special Installation Notes

### TA-Lib (Technical Analysis Library)

TA-Lib requires system-level dependencies and can be tricky to install.

#### Windows
```bash
# Download wheel from: https://github.com/cgohlke/talib-build/releases
# Install the appropriate .whl file for your Python version
pip install TA_Lib‑0.4.28‑cp311‑cp311‑win_amd64.whl
```

#### macOS
```bash
# Using Homebrew
brew install ta-lib

# Then install Python wrapper
pip install TA-Lib
```

#### Linux (Ubuntu/Debian)
```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install build-essential wget

# Download and install TA-Lib C library
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
cd ..

# Install Python wrapper
pip install TA-Lib
```

**If TA-Lib installation fails:**
The project uses `pandas-ta` as a fallback, which is pure Python and requires no system dependencies.

---

### TensorFlow GPU Support (Optional)

For faster model training with NVIDIA GPU:

```bash
# Uninstall CPU version
pip uninstall tensorflow

# Install GPU version (requires CUDA toolkit)
pip install tensorflow[and-cuda]

# Verify GPU is detected
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**Requirements:**
- NVIDIA GPU with CUDA Compute Capability 3.5+
- CUDA Toolkit 11.8 or higher
- cuDNN 8.6 or higher

---

## 🔧 Development Setup

If you want to contribute or modify the code:

### 1. Install Development Dependencies
```bash
pip install -r requirements-minimal.txt -r requirements-dev.txt
```

### 2. Install Pre-commit Hooks (Optional)
```bash
pre-commit install
```

### 3. Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_data/test_data_fetcher.py
```

### 4. Code Formatting
```bash
# Format code with black
black src/ tests/

# Sort imports
isort src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

---

## 📦 Package Installation (Optional)

To install the project as a package:

```bash
# Development installation (editable)
pip install -e .

# Or regular installation
pip install .
```

---

## 🔍 Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'src'`
**Solution:**
```bash
# Make sure you're in the project root directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Or add to your shell profile
echo 'export PYTHONPATH="${PYTHONPATH}:$(pwd)"' >> ~/.bashrc
```

### Issue: Streamlit not opening in browser
**Solution:**
```bash
# Explicitly specify host and port
streamlit run app.py --server.port 8501 --server.address localhost
```

### Issue: TensorFlow installation errors
**Solution:**
```bash
# Try installing specific compatible version
pip install tensorflow==2.13.0 --upgrade

# Or use conda
conda install tensorflow -c conda-forge
```

### Issue: Memory errors during simulation
**Solution:**
- Reduce number of simulations
- Use `num_simulations=1000` instead of 10000
- Close other applications
- Consider using cloud resources (Google Colab, AWS)

---

## 🌐 Cloud Deployment

### Google Colab (Free)
```python
# In Colab notebook
!git clone <your-repo-url>
%cd monte-carlo-stock-predictor
!pip install -r requirements-minimal.txt -q
```

### Streamlit Cloud (Free)
1. Push code to GitHub
2. Connect repository at [share.streamlit.io](https://share.streamlit.io)
3. Deploy `app.py`

---

## ✅ Verify Installation

Run this comprehensive check:

```python
# Create a file: check_installation.py
import sys

def check_package(package_name):
    try:
        __import__(package_name)
        print(f"✓ {package_name}")
        return True
    except ImportError:
        print(f"✗ {package_name} - NOT INSTALLED")
        return False

packages = [
    'numpy', 'pandas', 'scipy',
    'tensorflow', 'sklearn', 'xgboost',
    'yfinance', 'statsmodels', 'arch',
    'matplotlib', 'seaborn', 'plotly',
    'streamlit', 'pandas_ta',
    'yaml', 'joblib', 'tqdm', 'loguru', 'pydantic'
]

print("Checking installation...\n")
results = [check_package(pkg) for pkg in packages]
print(f"\n{sum(results)}/{len(packages)} packages installed successfully")

if sum(results) == len(packages):
    print("\n🎉 All packages installed! You're ready to go!")
else:
    print("\n⚠️  Some packages are missing. Please install them.")
```

Run with:
```bash
python check_installation.py
```

---

## 📚 Next Steps

After installation:
1. Read the [README.md](README.md)
2. Explore notebooks in `notebooks/`
3. Run the Streamlit app: `streamlit run app.py`
4. Check out [USER_GUIDE.md](docs/USER_GUIDE.md)

---

## 🆘 Getting Help

- **Issues:** Open an issue on GitHub
- **Questions:** Check the documentation in `docs/`
- **Updates:** `git pull` to get latest changes

---

**Installation successful?** Let's start building! 🚀