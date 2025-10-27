#!/usr/bin/env python3
"""
Heart Disease Prediction System - Automated Setup Script
Run this script to set up the complete project structure
"""

import os
import sys
import subprocess

def print_header(text):
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def create_directory_structure():
    """Create project directory structure"""
    print_header("📁 Creating Project Structure")
    
    directories = [
        'models',
        'templates',
        'static',
        'static/css',
        'static/js',
        'notebooks',
        'data'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created: {directory}/")
    
    print("\n✨ Directory structure created successfully!")

def create_requirements_file():
    """Create requirements.txt"""
    print_header("📝 Creating requirements.txt")
    
    requirements = """flask==3.0.0
flask-cors==4.0.0
pandas==2.1.3
numpy==1.26.2
scikit-learn==1.3.2
xgboost==2.0.3
lightgbm==4.1.0
catboost==1.2.2
imbalanced-learn==0.11.0
joblib==1.3.2
gunicorn==21.2.0
"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    
    print("✅ requirements.txt created")

def create_gitignore():
    """Create .gitignore file"""
    print_header("🔒 Creating .gitignore")
    
    gitignore_content = """# Virtual Environment
venv/
env/
ENV/

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python

# Models (too large for git)
models/*.joblib
*.pkl

# Data
data/*.csv
data/*.data

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Logs
*.log

# Environment variables
.env
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    
    print("✅ .gitignore created")

def create_readme():
    """Create README.md"""
    print_header("📖 Creating README.md")
    
    readme = """# Heart Disease Prediction System

## Quick Start

1. **Train the model** (in Colab or locally):
   ```bash
   python train_model.py
   ```

2. **Start the server**:
   ```bash
   python app.py
   ```

3. **Open browser**:
   ```
   http://localhost:5000
   ```

## Features
- 🎯 87%+ accuracy binary classification
- 💊 Severity assessment (Normal/Mild/Severe)
- 🌐 Modern web interface
- 📊 Real-time predictions
- 🔬 ML-powered using XGBoost

## Tech Stack
- **Backend**: Flask, Python
- **ML Models**: XGBoost, LightGBM, CatBoost
- **Dataset**: UCI Cleveland Heart Disease
- **Frontend**: HTML5, CSS3, JavaScript

## API Endpoints
- `GET /api/health` - Health check
- `POST /api/predict` - Make prediction
- `GET /api/feature-importance` - Get feature importance

## Project Structure
```
heart-disease-prediction/
├── app.py                    # Flask backend
├── templates/
│   └── index.html           # Frontend
├── models/                  # Trained models (generated)
├── requirements.txt         # Dependencies
└── README.md               # This file
```

## License
MIT License
"""
    
    with open('README.md', 'w') as f:
        f.write(readme)
    
    print("✅ README.md created")

def create_procfile():
    """Create Procfile for Heroku deployment"""
    print_header("🚀 Creating Procfile (for Heroku)")
    
    with open('Procfile', 'w') as f:
        f.write('web: gunicorn app:app\n')
    
    print("✅ Procfile created")

def check_python_version():
    """Check if Python version is compatible"""
    print_header("🐍 Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_dependencies():
    """Install Python dependencies"""
    print_header("📦 Installing Dependencies")
    
    response = input("Install dependencies now? (y/n): ").lower()
    
    if response == 'y':
        print("\nInstalling packages... (this may take a few minutes)")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
            print("\n✅ All dependencies installed successfully!")
        except subprocess.CalledProcessError:
            print("\n❌ Failed to install dependencies. Please run manually:")
            print("   pip install -r requirements.txt")
    else:
        print("\n⚠️  Remember to install dependencies later:")
        print("   pip install -r requirements.txt")

def create_sample_env():
    """Create sample .env file"""
    print_header("⚙️ Creating .env.example")
    
    env_content = """# Flask Configuration
FLASK_APP=app.py
FLASK_ENV=development
SECRET_KEY=your-secret-key-here

# Server Configuration
HOST=0.0.0.0
PORT=5000

# Model Paths (optional, defaults to models/)
MODEL_PATH=models/

# API Configuration
API_RATE_LIMIT=100
"""
    
    with open('.env.example', 'w') as f:
        f.write(env_content)
    
    print("✅ .env.example created")

def print_next_steps():
    """Print next steps for the user"""
    print_header("🎉 Setup Complete!")
    
    print("""
Next Steps:
-----------

1. 📊 Train the Model:
   - Open Google Colab
   - Run the training code provided
   - Download the 4 model files (.joblib)
   - Place them in the models/ directory:
     • models/heart_disease_binary_model.joblib
     • models/heart_disease_severity_model.joblib
     • models/scaler.joblib
     • models/feature_names.joblib

2. 📝 Add the Code Files:
   - Copy app.py to the project root
   - Copy index.html to templates/

3. 🚀 Run the Application:
   python app.py

4. 🌐 Open Browser:
   http://localhost:5000

5. 🧪 Test the API:
   curl http://localhost:5000/api/health

Need Help?
----------
Check README.md for detailed instructions and troubleshooting.

Happy Coding! 💻❤️
""")

def main():
    """Main setup function"""
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║   Heart Disease Prediction System - Automated Setup           ║
    ║   Version 1.0.0                                                ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create project structure
    create_directory_structure()
    create_requirements_file()
    create_gitignore()
    create_readme()
    create_procfile()
    create_sample_env()
    
    # Optional: Install dependencies
    install_dependencies()
    
    # Print next steps
    print_next_steps()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ An error occurred: {e}")
        sys.exit(1)
        