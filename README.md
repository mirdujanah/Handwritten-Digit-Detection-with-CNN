# Handwritten Digit Detection with CNN

This project uses a Convolutional Neural Network (CNN) to detect handwritten digits from the MNIST dataset.

## Features
- Train a CNN on the MNIST dataset
- Evaluate model accuracy
- Predict digits from new images


## Step-by-Step Module Installation

### 1. Install Python (if not already installed)
Make sure Python 3.7 or higher is installed. You can check with:
```bash
python3 --version
```
If not installed, download from [python.org](https://www.python.org/downloads/).

### 2. Create a Virtual Environment (Recommended)
This keeps your project dependencies isolated.
```bash
python3 -m venv venv
```

### 3. Activate the Virtual Environment
- On **Windows**:
  ```bash
  venv\Scripts\activate
  ```
- On **macOS/Linux**:
  ```bash
  source venv/bin/activate
  ```

### 4. Upgrade pip (Optional but recommended)
```bash
python -m pip install --upgrade pip
```

### 5. Install Required Modules
Install all dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 6. Verify Installation
Check that modules are installed:
```bash
python -c "import tensorflow, numpy, matplotlib; print('All modules installed!')"
```

---

## Usage
- To train and evaluate the model, run:
  ```bash
  python main.py
  ```

- To use the trained model for predictions, add your image and modify the code in `main.py` as needed.

## Requirements
See `requirements.txt` for dependencies.

## Project Structure
- `main.py` - Main script for training, evaluation, and prediction
- `requirements.txt` - Python dependencies

## License
MIT
