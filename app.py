from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

# Print current directory
print(f"📂 Current working directory: {os.getcwd()}")

# Global variables for models
models = None
scaler = None
feature_names = None

def load_models():
    """Load all trained models"""
    global models, scaler, feature_names
    
    print("Loading models...")
    try:
        models = {
            'binary': joblib.load('Models/heart_disease_binary_model.joblib'),
            'severity': joblib.load('Models/heart_disease_severity_model.joblib')
        }
        scaler = joblib.load('Models/scaler.joblib')
        feature_names = joblib.load('Models/feature_names.joblib')
        print("✅ Models loaded successfully!")
        print(f"📋 Expected features: {feature_names}")
        return True
    except Exception as e:
        print(f"⚠️ Error loading models: {e}")
        print("Make sure you've trained and saved the models first!")
        return False

# Load models on startup
load_models()

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': models is not None,
        'expected_features': feature_names if feature_names else []
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Check if models are loaded
        if models is None:
            return jsonify({
                'success': False,
                'message': 'Models not loaded. Please restart the server.'
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'message': 'No data provided'
            }), 400
        
        print(f"\n📥 Received data: {data}")
        print(f"📋 Expected features: {feature_names}")
        print(f"📋 Received keys: {list(data.keys())}")
        
        # Extract features in correct order
        try:
            features = []
            for feature_name in feature_names:
                value = data.get(feature_name)
                if value is None:
                    print(f"❌ Missing feature: {feature_name}")
                    return jsonify({
                        'success': False,
                        'message': f'Missing required field: {feature_name}'
                    }), 400
                features.append(float(value))
            
            print(f"✅ Extracted features: {features}")
            
            # Convert to numpy array and reshape
            features_array = np.array(features).reshape(1, -1)
            
            # Scale features
            features_scaled = scaler.transform(features_array)
            print(f"✅ Features scaled successfully")
            
            # Binary prediction
            binary_prediction = models['binary'].predict(features_scaled)[0]
            binary_proba = models['binary'].predict_proba(features_scaled)[0]
            
            has_disease = bool(binary_prediction == 1)
            disease_probability = float(binary_proba[1] * 100)
            confidence = float(max(binary_proba) * 100)
            
            print(f"✅ Binary prediction: {has_disease} (probability: {disease_probability:.2f}%)")
            
            # Prepare response
            response = {
                'success': True,
                'has_disease': has_disease,
                'disease_probability': disease_probability,
                'confidence': confidence
            }
            
            # If disease detected, get severity
            if has_disease:
                severity_prediction = models['severity'].predict(features_scaled)[0]
                severity_proba = models['severity'].predict_proba(features_scaled)[0]
                
                print(f"✅ Severity prediction: {severity_prediction}")
                
                # Map severity levels
                severity_map = {
                    0: 'No Disease',
                    1: 'Mild',
                    2: 'Moderate',
                    3: 'Severe',
                    4: 'Very Severe'
                }
                
                response['severity'] = severity_map.get(severity_prediction, 'Unknown')
                response['severity_probabilities'] = {
                    severity_map[i]: float(prob * 100)
                    for i, prob in enumerate(severity_proba)
                }
            
            print(f"✅ Sending response: {response}\n")
            return jsonify(response)
            
        except ValueError as ve:
            print(f"❌ ValueError: {ve}")
            return jsonify({
                'success': False,
                'message': f'Invalid input value: {str(ve)}'
            }), 400
            
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'Prediction error: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("🚀 Heart Disease Prediction API Server")
    print("=" * 80)
    print(f"\n📍 Server running at: http://localhost:5000")
    print(f"📍 API endpoint: http://localhost:5000/api/predict")
    print(f"📍 Health check: http://localhost:5000/api/health")
    print(f"\n⌨️  Press Ctrl+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)