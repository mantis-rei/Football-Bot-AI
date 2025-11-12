"""
Setup script to initialize the betting bot project.
Creates necessary directories and checks dependencies.
"""

from pathlib import Path
import sys

def create_directories():
    """Create necessary directories for the project."""
    directories = [
        "data/raw_snapshots",
        "data/processed",
        "data/historical",
        "data/predictions",
        "models"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost",
        "lightgbm",
        "joblib",
        "requests",
        "streamlit",
        "fastapi"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All required packages are installed")
        return True

def main():
    print("🚀 Setting up AI Soccer Betting Bot...\n")
    
    # Create directories
    print("📁 Creating directories...")
    create_directories()
    
    # Check dependencies
    print("\n📦 Checking dependencies...")
    deps_ok = check_dependencies()
    
    # Check for .env file
    print("\n🔐 Checking configuration...")
    if not Path(".env").exists():
        print("⚠️  .env file not found. Creating .env.example...")
        if Path(".env.example").exists():
            print("   Copy .env.example to .env and add your API keys")
    else:
        print("✅ .env file found")
    
    print("\n" + "="*50)
    if deps_ok:
        print("✅ Setup complete!")
        print("\nNext steps:")
        print("1. Add API keys to .env file (optional)")
        print("2. Run: python scraper.py (to collect data)")
        print("3. Run: python parser.py (to process data)")
        print("4. Run: jupyter notebook train_model.ipynb (to train model)")
        print("5. Run: streamlit run app.py (to view predictions)")
    else:
        print("⚠️  Setup incomplete. Please install missing packages.")
    print("="*50)

if __name__ == "__main__":
    main()

