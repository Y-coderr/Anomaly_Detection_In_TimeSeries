# Anomaly Detection in Time Series using LSTM/GRU

This project implements anomaly detection in time series data using custom LSTM/GRU neural networks on the NASA C-MAPSS Turbofan Engine dataset. The implementation focuses on detecting anomalies in sensor readings by predicting Remaining Useful Life (RUL) or through reconstruction error analysis.

## Dataset

The project uses the NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset:

- `train_FD001.txt`: Training data
- `test_FD001.txt`: Test data
- `RUL_FD001.txt`: Remaining Useful Life values for test data

Each row in the dataset represents one engine cycle and contains:
- Engine ID
- Cycle number
- 3 operational settings
- 21 sensor measurements

## Project Structure

```
├── data/                # NASA C-MAPSS dataset files
├── notebooks/          # Jupyter notebooks for EDA and preprocessing
├── src/
│   ├── models/         # Custom LSTM/GRU implementation
│   ├── utils/          # Data loading and preprocessing utilities
│   ├── train.py        # Training loop implementation
│   ├── evaluate.py     # Evaluation and anomaly detection logic
├── results/            # Saved models, plots, and metrics
├── main.py            # Main entry point
├── requirements.txt    # Project dependencies
```

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the NASA C-MAPSS dataset and place the files in the `data/` directory:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

## Usage

### Training

To train the model:

```bash
python main.py --mode train --model-type lstm --sequence-length 50
```

Optional arguments:
- `--model-type`: Choose between 'lstm' or 'gru'
- `--sequence-length`: Length of input sequences (default: 50)
- `--hidden-size`: Number of hidden units (default: 128)
- `--batch-size`: Training batch size (default: 32)
- `--epochs`: Number of training epochs (default: 100)
- `--learning-rate`: Learning rate (default: 0.001)

### Evaluation

To evaluate the model and detect anomalies:

```bash
python main.py --mode evaluate --model-type lstm
```

## Features

1. **Custom RNN Implementations**
   - Hardcoded LSTM and GRU cells
   - Sequence-to-one architecture for RUL prediction

2. **Anomaly Detection**
   - Based on RUL prediction error
   - Optional: reconstruction error-based detection

3. **Training Features**
   - Early stopping
   - Model checkpointing
   - Training curves visualization

4. **Evaluation Metrics**
   - RMSE for RUL prediction
   - Precision, Recall, F1 for anomaly detection
   - Visualization of anomaly detection results

## License

This project is licensed under the MIT License - see the LICENSE file for details.