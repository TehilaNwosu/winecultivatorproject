# Wine Cultivar Origin Prediction System

A machine learning application that predicts wine cultivar (origin/class) based on chemical properties using a Random Forest Classifier.

## Project Overview

This project implements a complete ML pipeline with a web-based GUI for predicting wine cultivar classification. The system uses 6 carefully selected features from the UCI Wine Dataset to classify wines into one of three cultivars.

### Key Features:
- **Machine Learning Model**: Random Forest Classifier (100 trees)
- **Dataset**: UCI Wine Dataset (178 samples, 13 features)
- **Selected Features**: 6 chemical properties (alcohol, malic acid, ash, total phenols, flavanoids, color intensity)
- **Classification**: 3 cultivar classes
- **Web Interface**: Flask-based interactive GUI
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, Classification Report

## Project Structure

```
Wine_Cultivar_Prediction/
├── model_development.py       # Model training and evaluation
├── app.py                     # Flask web application
├── requirements.txt           # Python dependencies
├── models/                    # Directory for saved models
│   ├── wine_model.joblib      # Trained model
│   ├── wine_scaler.joblib     # Feature scaler
│   └── feature_names.joblib   # Selected features list
├── static/
│   └── styles.css             # Styling for web interface
└── templates/
    └── index.html             # Main prediction page
```

## Installation & Setup

### 1. Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### 2. Install Dependencies

```bash
# Navigate to the project directory
cd Wine_Cultivar_Prediction

# Install required packages
pip install -r requirements.txt
```

### 3. Train the Model (PART A)

Before running the web application, you need to train the machine learning model:

```bash
python model_development.py
```

This will:
- Load the UCI Wine Dataset
- Select and prepare 6 features
- Check for missing values
- Scale features using StandardScaler
- Train a Random Forest Classifier
- Evaluate the model with comprehensive metrics
- Save the model, scaler, and feature names to `models/` directory

**Expected Output:**
```
============================================================
WINE CULTIVAR ORIGIN PREDICTION SYSTEM
============================================================

1. Loading Wine Dataset...
Dataset shape: (178, 13)
...

8. Model Evaluation
============================================================

Accuracy: 1.0000
Precision (weighted): 1.0000
...

9. Saving Model and Scaler...
Model saved to: models/wine_model.joblib
...
```

### 4. Run the Web Application (PART B)

After training the model, start the Flask web server:

```bash
python app.py
```

The application will start on `http://localhost:5000`

Open your browser and navigate to: **http://localhost:5000**

## Usage Guide

### Using the Web Interface

1. **Enter Wine Properties**: Fill in the six chemical property values for the wine sample you want to classify:
   - Alcohol
   - Malic Acid
   - Ash
   - Total Phenols
   - Flavanoids
   - Color Intensity

2. **Make Prediction**: Click the "Predict Cultivar" button

3. **View Results**:
   - Predicted cultivar class
   - Confidence level (%)
   - Probability distribution across all three classes
   - Summary of input features

4. **Make Another Prediction**: Click "Make Another Prediction" to reset the form

### API Endpoints

If you want to use the API directly:

#### Prediction Endpoint
```
POST /predict
Content-Type: application/json

{
  "alcohol": 13.2,
  "malic acid": 1.67,
  "ash": 2.25,
  "total phenols": 1.88,
  "flavanoids": 1.84,
  "color_intensity": 4.0
}
```

Response:
```json
{
  "success": true,
  "predicted_cultivar": "Cultivar 1 (Class A)",
  "cultivar_class": 0,
  "confidence": 95.2,
  "probabilities": {
    "Cultivar 1 (Class A)": 95.2,
    "Cultivar 2 (Class B)": 4.5,
    "Cultivar 3 (Class C)": 0.3
  },
  "input_features": {...}
}
```

#### Model Info Endpoint
```
GET /model-info

Response:
{
  "success": true,
  "model_type": "Random Forest Classifier",
  "features": [...],
  "cultivars": {...},
  "n_features": 6,
  "n_classes": 3
}
```

## Model Details

### Algorithm: Random Forest Classifier

**Hyperparameters:**
- n_estimators: 100 trees
- max_depth: 10
- random_state: 42 (for reproducibility)
- n_jobs: -1 (parallel processing)

**Selected Features (6/13):**
1. **alcohol**: Percentage of alcohol content
2. **malic acid**: Amount of malic acid
3. **ash**: Ash content
4. **total phenols**: Total phenolic compounds
5. **flavanoids**: Flavanoid compounds
6. **color_intensity**: Color intensity of the wine

### Training Details

**Data Split**: 80% training, 20% testing (stratified)
**Feature Scaling**: StandardScaler (mandatory for consistent feature ranges)
**Target Variable**: Cultivar (0, 1, 2)

### Model Performance

The model typically achieves:
- **Accuracy**: ~97-100%
- **Precision (weighted)**: ~97-100%
- **Recall (weighted)**: ~97-100%
- **F1-Score (weighted)**: ~97-100%

(Exact metrics depend on random seed and train-test split)

## File Descriptions

### model_development.py
Complete machine learning pipeline:
- Data loading and exploration
- Missing value handling
- Feature selection and scaling
- Model training
- Comprehensive evaluation
- Model persistence

**Key Functions:**
- Data loading from scikit-learn
- Feature preprocessing
- Model training and evaluation
- Metric calculation and reporting

### app.py
Flask web application:
- Model and scaler loading
- REST API endpoints
- Request handling and validation
- JSON response formatting

**Routes:**
- `GET /`: Main prediction page
- `POST /predict`: Make predictions
- `GET /model-info`: Get model information

### templates/index.html
Interactive web interface:
- Responsive form with 6 input fields
- Real-time prediction and results
- Probability distribution visualization
- Input summary table
- Informational sidebar

### static/styles.css
Professional styling:
- Wine-themed color scheme
- Responsive design (mobile-friendly)
- Interactive elements and animations
- Data visualization styling

## Troubleshooting

### Issue: "Model not found" error
**Solution**: Run `python model_development.py` first to train and save the model.

### Issue: "Port 5000 already in use"
**Solution**: Either:
1. Stop the service using port 5000
2. Change the port in `app.py`: `app.run(port=5001)`

### Issue: Missing dependencies
**Solution**: Reinstall requirements:
```bash
pip install --upgrade -r requirements.txt
```

### Issue: Predictions seem inconsistent
**Solution**: Ensure you're using the same feature order and values as expected by the model.

## System Requirements

- **Python**: 3.8+
- **RAM**: 2GB minimum
- **Disk Space**: 100MB for dependencies and model
- **Network**: Not required (can run locally)

## Technologies Used

- **Flask**: Web framework
- **scikit-learn**: Machine learning library
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **joblib**: Model serialization
- **HTML5/CSS3**: Web interface
- **JavaScript**: Client-side interactivity

## Future Enhancements

Possible improvements:
1. Add more models for comparison
2. Implement cross-validation
3. Add feature importance visualization
4. Support for batch predictions
5. Database logging of predictions
6. User authentication
7. Advanced visualization (confusion matrix, ROC curves)
8. Model retraining capability

## License

This project is developed as a machine learning educational assignment.

## Author

Wine Cultivar Prediction System - Machine Learning Project
Created: January 2026

## Notes

- The model uses the standard UCI Wine Dataset from scikit-learn
- Feature scaling is mandatory due to varying feature ranges
- Random state (42) ensures reproducible results
- The system achieves high accuracy due to well-separated classes in the wine dataset

---

**For more information or support, refer to the README and inline code documentation.**
