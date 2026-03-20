# Radar Signal Classification Enhanced V2 (Shannon Wavelet)

## Overview
This project implements a radar signal classification system using Shannon wavelet features. The system is designed to classify different types of radar signals with high accuracy, focusing on the extraction and analysis of wavelet coefficients.

## Features
- **Wavelet-based Feature Extraction**: Uses Shannon wavelet transform with level 3 decomposition
- **Advanced Signal Processing**: Enhanced signal processing with Shannon wavelet features
- **Neural Network Classification**: Deep learning model for accurate signal classification
- **Comprehensive Analysis**: Detailed performance metrics and visualizations
- **AM Signal Analysis**: Special handling and analysis of AM-related signals

## Technical Details

### Signal Processing
The input vector is constructed using Shannon wavelet transform:
- **Wavelet Transform**: Multi-scale decomposition using Shannon wavelet with level 3 decomposition
- **Feature Vector**: Concatenated wavelet coefficients from all decomposition levels
- **Feature Dimension**: Variable based on signal length and decomposition level

### Model Architecture
- **Input Layer**: Accepts wavelet coefficients
- **Dense Layers**: 
  - First layer: 128 neurons with ReLU activation
  - Second layer: 64 neurons with ReLU activation
- **Output Layer**: Softmax activation for multi-class classification
- **Regularization**: 
  - Batch Normalization
  - Dropout (0.5)
  - L2 Regularization

### Training Process
- **Optimizer**: Adam with learning rate 0.0005
- **Loss Function**: Sparse Categorical Crossentropy
- **Early Stopping**: Monitors validation loss with patience of 15 epochs
- **Learning Rate Reduction**: Adaptive reduction based on validation loss
- **Class Weighting**: Custom weights for imbalanced classes

## Performance
- **Overall Accuracy**: 96.40% on the test set
- **AM Signal Accuracy**: 93.28% specific to AM_combined class
- **Training Progress**:
  - Epoch 1: 45.08%
  - Epoch 5: 86.86%
  - Epoch 10: 90.98%
  - Epoch 20: 92.64%
  - Epoch 30: 93.42%

## Project Structure
```
.
├── main.py                 # Main entry point
├── src/
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── model.py           # Neural network model
│   ├── train.py           # Training logic
│   └── utils.py           # Utility functions
├── results/               # Output directory
│   ├── models/           # Saved models
│   ├── plots/            # Visualization plots
│   └── logs/             # Training logs
└── requirements.txt       # Project dependencies
```

## Requirements
- Python 3.8+
- TensorFlow 2.x
- NumPy
- PyWavelets
- scikit-learn
- matplotlib
- seaborn
- h5py

## Usage
```bash
python main.py --train_dataset path/to/train.h5 --test_dataset path/to/test.h5
```

### Command Line Arguments
- `--train_dataset`: Path to training HDF5 dataset (required)
- `--test_dataset`: Path to test HDF5 dataset (optional)
- `--data_percentage`: Percentage of data to use (0.0 to 1.0)
- `--samples_per_class`: Number of samples per class
- `--epochs`: Number of training epochs
- `--batch_size`: Training batch size
- `--cross_validation`: Enable cross-validation
- `--cv_splits`: Number of cross-validation splits
- `--combine_am`: Combine AM-related signals into one class
- `--no_class_weights`: Disable class weights
- `--no_early_stopping`: Disable early stopping

## Results and Visualizations
The system generates:
- Training history plots
- Confusion matrices
- Class distribution analysis
- Signal examples visualization
- Detailed performance metrics

## Future Improvements
1. Optimize Shannon wavelet parameters for better feature extraction
2. Compare performance with other wavelet families
3. Analyze relationship between number of wavelet coefficients and classification accuracy

## License
[Add your license information here]

## Contact
[Add your contact information here]
