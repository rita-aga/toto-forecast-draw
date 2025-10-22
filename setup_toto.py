#!/usr/bin/env python3
"""
Setup script for Toto Time Series Foundation Model

This script helps set up the real Toto model for LRU cache traffic forecasting.
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_git():
    """Check if git is available"""
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error("Git is not installed or not in PATH")
        return False

def clone_toto_repo():
    """Clone the Toto repository"""
    toto_dir = Path("toto")
    
    if toto_dir.exists():
        logger.info("Toto repository already exists")
        return True
    
    try:
        logger.info("Cloning Toto repository from GitHub...")
        subprocess.run([
            "git", "clone", 
            "https://github.com/DataDog/toto.git"
        ], check=True)
        logger.info("Successfully cloned Toto repository")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to clone Toto repository: {e}")
        return False

def install_toto_dependencies():
    """Install Toto dependencies"""
    try:
        logger.info("Installing Toto dependencies...")
        
        # Install from requirements.txt if it exists in toto repo
        toto_requirements = Path("toto/requirements.txt")
        if toto_requirements.exists():
            subprocess.run([
                sys.executable, "-m", "pip", "install", 
                "-r", str(toto_requirements)
            ], check=True)
        
        # Install additional dependencies
        subprocess.run([
            sys.executable, "-m", "pip", "install",
            "torch", "numpy", "matplotlib", "transformers", "accelerate"
        ], check=True)
        
        logger.info("Successfully installed dependencies")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install dependencies: {e}")
        return False

def setup_python_path():
    """Add Toto to Python path"""
    toto_path = Path("toto/toto").resolve()  # The actual Python modules are in toto/toto/
    
    if not toto_path.exists():
        logger.error("Toto Python modules directory not found")
        return False
    
    # Create a .pth file to add toto to Python path
    try:
        import site
        site_packages = site.getsitepackages()[0]
        pth_file = Path(site_packages) / "toto.pth"
        
        with open(pth_file, 'w') as f:
            f.write(str(toto_path))
        
        logger.info(f"Added Toto to Python path via {pth_file}")
        return True
    except Exception as e:
        logger.warning(f"Could not add to site-packages: {e}")
        logger.info(f"Please add {toto_path} to your PYTHONPATH manually")
        logger.info(f"Or run: export PYTHONPATH=$PYTHONPATH:{toto_path}")
        return True

def test_toto_import():
    """Test if Toto can be imported"""
    try:
        # Add current directory to path for testing
        toto_path = Path("toto/toto").resolve()  # The actual Python modules are in toto/toto/
        if str(toto_path) not in sys.path:
            sys.path.insert(0, str(toto_path))
        
        from model.toto import Toto
        from inference.forecaster import TotoForecaster
        from data.util.dataset import MaskedTimeseries
        
        logger.info("✓ Successfully imported Toto modules")
        return True
    except ImportError as e:
        logger.error(f"✗ Failed to import Toto modules: {e}")
        logger.error("Make sure the Toto repository is properly cloned and dependencies are installed")
        return False

def download_model_weights():
    """Download Toto model weights"""
    try:
        logger.info("Testing model download...")
        
        # Add toto to path
        toto_path = Path("toto/toto").resolve()  # The actual Python modules are in toto/toto/
        if str(toto_path) not in sys.path:
            sys.path.insert(0, str(toto_path))
        
        from model.toto import Toto
        
        # This will download the model if not already cached
        logger.info("Downloading Toto model weights (this may take a while)...")
        model = Toto.from_pretrained('Datadog/Toto-Open-Base-1.0')
        logger.info("✓ Successfully downloaded Toto model weights")
        return True
    except Exception as e:
        logger.error(f"✗ Failed to download model weights: {e}")
        return False

def main():
    """Main setup function"""
    logger.info("Setting up Toto Time Series Foundation Model...")
    
    # Check prerequisites
    if not check_git():
        logger.error("Please install git first")
        return False
    
    # Clone repository
    if not clone_toto_repo():
        return False
    
    # Install dependencies
    if not install_toto_dependencies():
        return False
    
    # Setup Python path
    if not setup_python_path():
        return False
    
    # Test import
    if not test_toto_import():
        return False
    
    # Download model weights
    if not download_model_weights():
        logger.warning("Model weights download failed, but you can try again later")
    
    logger.info("\n" + "="*50)
    logger.info("✓ Toto setup completed successfully!")
    logger.info("You can now run the real Toto forecasting:")
    logger.info("  python toto_forecast.py")
    logger.info("  python evaluator.py .")
    logger.info("="*50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 