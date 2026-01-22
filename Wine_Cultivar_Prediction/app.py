"""
Wine Cultivar Origin Prediction System - Flask Web Application
Refactored Flask app for wine cultivar classification.
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# Initialize Flask App
app = Flask(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Cultivar mapping (Class ID -> Human Readable Label)
CULTIVAR_MAP = {
    0: 'Cultivar 1 (Class A)',
    1: 'Cultivar 2 (Class B)',
    2: 'Cultivar 3 (Class C)'
}

# Container for ML artifacts
ml_resources = {}

def load_ml_resources():
    """Load model, scaler, and feature names into memory."""
    try:
        paths = {
            'model': 'wine_model.joblib',
            'scaler': 'wine_scaler.joblib',
            'features': 'feature_names.joblib'
        }
        
        for key, filename in paths.items():
            full_path = os.path.join(MODELS_DIR, filename)
            if not os.path.exists(full_path):
                raise FileNotFoundError(f"Missing artifact: {full_path}")
            ml_resources[key] = joblib.load(full_path)
            
        print(f"✓ ML Resources loaded. Active features: {ml_resources['features']}")
        return True
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load ML resources. {str(e)}")
        return False

# Initialize resources on startup
load_ml_resources()

# ========================================
# ROUTES
# ========================================

@app.route('/')
def index():
    """Render the main prediction interface."""
    # Fallback if features failed to load
    features = ml_resources.get('features', [])
    return render_template('index.html', features=features)

@app.route('/predict', methods=['POST'])
def predict():
    """
    API Endpoint: Predict wine cultivar from chemical properties.
    """
    if not ml_resources:
        return jsonify({'success': False, 'error': 'Model not initialized'}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        # Extract features ensuring correct order
        feature_names = ml_resources['features']
        feature_values = []
        
        for f in feature_names:
            val = data.get(f)
            if val is None:
                return jsonify({'success': False, 'error': f'Missing feature: {f}'}), 400
            feature_values.append(float(val))

        # Preprocess
        input_vector = np.array([feature_values])
        scaled_input = ml_resources['scaler'].transform(input_vector)

        # Predict
        model = ml_resources['model']
        prediction_idx = model.predict(scaled_input)[0]
        probs = model.predict_proba(scaled_input)[0]

        # Format Response
        response = {
            'success': True,
            'predicted_cultivar': CULTIVAR_MAP.get(prediction_idx, "Unknown"),
            'cultivar_class': int(prediction_idx),
            'confidence': float(np.max(probs)) * 100,
            'probabilities': {
                CULTIVAR_MAP[i]: float(p) * 100 
                for i, p in enumerate(probs)
            },
            'input_features': dict(zip(feature_names, feature_values))
        }

        return jsonify(response)

    except ValueError:
        return jsonify({'success': False, 'error': 'Invalid numerical input'}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/model-info')
def model_info():
    """API Endpoint: Metadata about the active model."""
    if not ml_resources:
        return jsonify({'success': False, 'error': 'Model not initialized'}), 500
        
    return jsonify({
        'success': True,
        'model_type': 'Random Forest Classifier',
        'features': ml_resources.get('features', []),
        'cultivars': CULTIVAR_MAP,
        'n_features': len(ml_resources.get('features', [])),
        'n_classes': len(CULTIVAR_MAP)
    })

# ========================================
# ERROR HANDLERS
# ========================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ========================================
# MAIN ENTRY POINT
# ========================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("WINE CULTIVAR PREDICTION SYSTEM (ACTIVE)")
    print("=" * 60)
    
    if ml_resources:
        print("Status: READY")
        print("URL: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Status: FAILED (Check logs)")