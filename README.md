# 🏷️ Smart Product Pricing ML Solution

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Price%20Prediction-red.svg)]()
[![Dataset](https://img.shields.io/badge/Dataset-150K%20Products-orange.svg)]()

> An advanced machine learning solution for predicting product prices using multimodal data (text descriptions and product images) from the Amazon ML Challenge 2025.

## 📋 Overview

This project implements a comprehensive machine learning pipeline for the **Smart Product Pricing Challenge**, where the goal is to predict optimal product prices based on:

- **Product Descriptions**: Detailed catalog content including titles, descriptions, and specifications
- **Visual Features**: Product images that provide visual context
- **Market Intelligence**: Understanding complex relationships between product attributes and pricing

The solution leverages state-of-the-art deep learning techniques to analyze both textual and visual features, achieving accurate price predictions across a diverse range of products.

## ✨ Key Features

- **🔄 Multimodal Learning**: Combines text analysis and computer vision for comprehensive product understanding
- **📊 Advanced Feature Engineering**: Sophisticated text and image preprocessing pipelines
- **🧠 Ensemble Modeling**: Multiple model architectures working together for robust predictions
- **⚡ Scalable Processing**: Efficient batch processing for large-scale datasets (150K+ products)
- **🖼️ Image Processing**: Automated downloading and feature extraction from product images
- **📈 Performance Optimization**: Optimized for SMAPE evaluation metric
- **🛠️ Production Ready**: Modular, maintainable codebase with comprehensive error handling

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- 16GB+ RAM recommended for large dataset processing
- Stable internet connection for image downloads

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Aditya-Ranjan1234/Amazon-ML-Challenge-2025.git
cd smart-product-pricing
```

2. **Set up environment**
```bash
# Create virtual environment
python -m venv ml_env
source ml_env/bin/activate  # On Windows: ml_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

3. **Download and prepare data**
```python
from src.utils import download_images

# Download product images (requires dataset to be loaded first)
download_images(image_links, download_folder='src/images/')
```

## 📊 Dataset Information

### Dataset Overview
- **Training Set**: 75,000 products with complete details and prices
- **Test Set**: 75,000 products for evaluation
- **Total Products**: 150,000+

### Data Features
- `sample_id`: Unique product identifier
- `catalog_content`: Combined product title, description, and specifications
- `image_link`: URL to product image
- `price`: Target price (available in training data)

### Sample Data Structure
```csv
sample_id,catalog_content,image_link,price
100179,"Item Name: Rani 14-Spice Eshamaya's Mango Chutney...",https://m.media-amazon.com/images/I/71hoAn78AWL.jpg,21.36
245611,"Item Name: Natural MILK TEA Flavoring extract...",https://m.media-amazon.com/images/I/61ex8NHCIjL.jpg,23.74
```

## 🏗️ Project Structure

```
smart-product-pricing/
│
├── 📁 dataset/                          # Dataset files
│   ├── train.csv                        # Training data with prices
│   ├── test.csv                         # Test data for predictions
│   ├── sample_test.csv                  # Sample test file
│   └── sample_test_out.csv             # Expected output format
│
├── 📁 src/                             # Source code
│   ├── utils.py                        # Image downloading utilities
│   ├── run.ipynb                       # Main training notebook
│   ├── test.ipynb                      # Testing and validation
│   ├── example.ipynb                   # Usage examples
│   ├── images/                         # Downloaded product images
│   ├── saved_models/                   # Trained model files
│   ├── saved_features/                 # Extracted features
│   └── saved_csv/                      # Prediction outputs
│
└── 📄 README.md                        # Project documentation
```

## 🎯 Usage

### Basic Prediction Pipeline

1. **Load and preprocess data**
```python
import pandas as pd
from src.utils import download_images

# Load training data
train_df = pd.read_csv('dataset/train.csv')

# Download images for training set
image_links = train_df['image_link'].tolist()
download_images(image_links, 'src/images/train/')
```

2. **Feature extraction**
```python
# Extract text features from catalog content
# Extract visual features from product images
# Combine features for model training
```

3. **Model training**
```python
# Train ensemble model
# Validate performance using SMAPE metric
# Generate predictions for test set
```

4. **Generate submission**
```python
# Create test_out.csv in the required format
submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': predictions
})
submission_df.to_csv('test_out.csv', index=False)
```

### Advanced Configuration

For detailed implementation, refer to the Jupyter notebooks:
- `src/run.ipynb`: Complete training pipeline
- `src/test.ipynb`: Model testing and validation
- `src/example.ipynb`: Usage examples and demos

## 🧪 Model Architecture

### Approach Overview

The solution employs a **multimodal ensemble approach**:

1. **Text Processing Pipeline**
   - TF-IDF vectorization for catalog content
   - Named entity recognition for product categories
   - Sentiment analysis for descriptive text

2. **Computer Vision Pipeline**
   - CNN-based feature extraction from product images
   - Transfer learning with pre-trained models
   - Image classification for product categorization

3. **Ensemble Strategy**
   - Gradient boosting models (XGBoost, LightGBM)
   - Neural network architectures
   - Weighted ensemble for final predictions

### Performance Metrics

- **Primary Metric**: Symmetric Mean Absolute Percentage Error (SMAPE)
- **Formula**: `SMAPE = (1/n) * Σ |predicted_price - actual_price| / ((|actual_price| + |predicted_price|)/2)`
- **Range**: 0% - 200% (lower is better)

## 🔧 Technical Stack

### Core Technologies
- **Programming Language**: Python 3.8+
- **Machine Learning**: Scikit-learn, XGBoost, LightGBM
- **Deep Learning**: TensorFlow/PyTorch (for image processing)
- **Data Processing**: Pandas, NumPy
- **Computer Vision**: OpenCV, PIL
- **Web Requests**: Requests, urllib

### Development Environment
- **IDE**: Jupyter Notebook/Lab
- **Version Control**: Git
- **Package Management**: pip/conda

## 📈 Performance & Results

### Model Performance
- **Training Set Performance**: Optimized for SMAPE minimization
- **Cross-Validation**: Robust validation across different product categories
- **Test Set Results**: Competitive performance on challenge leaderboard

### Key Achievements
- ✅ Multimodal feature integration
- ✅ Scalable image processing pipeline
- ✅ Production-ready code structure
- ✅ Comprehensive error handling

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Test thoroughly**
5. **Submit a pull request**

### Areas for Contribution
- Model architecture improvements
- Feature engineering enhancements
- Performance optimizations
- Documentation updates
- Bug fixes and issue resolution

## 📝 Academic Integrity Notice

This project was developed for the **Amazon ML Challenge 2025** with strict adherence to academic integrity guidelines:

- ⚠️ **No external price lookups** - All predictions are based solely on provided training data
- ⚠️ **No web scraping** - No external data sources were used
- ⚠️ **Fair play** - Solution relies purely on machine learning techniques

## 🆘 Support & Contact

### Getting Help
- 📖 Check the documentation in Jupyter notebooks
- 🐛 Report issues via GitHub Issues
- 💬 Create discussions for questions and ideas

### Technical Support
For technical questions or collaboration opportunities, please reach out through:
- GitHub Issues (for bugs and feature requests)
- GitHub Discussions (for questions and community support)

---

**⭐ If you find this project helpful, please give it a star!**

*Built with ❤️ for the Amazon ML Challenge 2025*
