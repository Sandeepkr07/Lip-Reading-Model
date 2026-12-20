"""
Quick test script to verify LipNet predictor setup
"""

import os
import sys

print("=" * 60)
print("LipNet Predictor - Setup Verification")
print("=" * 60)

# Check if model files exist
base_path = os.path.dirname(os.path.abspath(__file__))
unseen_path = os.path.join(base_path, '..', 'LipNet', 'evaluation', 'models', 'unseen-weights178.h5')
overlapped_path = os.path.join(base_path, '..', 'LipNet', 'evaluation', 'models', 'overlapped-weights368.h5')

unseen_path = os.path.normpath(unseen_path)
overlapped_path = os.path.normpath(overlapped_path)

print("\n📁 Checking Model Files:")
print(f"   Unseen Model: {unseen_path}")
if os.path.exists(unseen_path):
    size_mb = os.path.getsize(unseen_path) / (1024 * 1024)
    print(f"   ✅ Found! Size: {size_mb:.2f} MB")
else:
    print(f"   ❌ Not found!")

print(f"\n   Overlapped Model: {overlapped_path}")
if os.path.exists(overlapped_path):
    size_mb = os.path.getsize(overlapped_path) / (1024 * 1024)
    print(f"   ✅ Found! Size: {size_mb:.2f} MB")
else:
    print(f"   ❌ Not found!")

# Try importing required libraries
print("\n📦 Checking Dependencies:")

try:
    import numpy as np
    print(f"   ✅ NumPy: {np.__version__}")
except ImportError:
    print("   ❌ NumPy not installed")

try:
    import cv2
    print(f"   ✅ OpenCV: {cv2.__version__}")
except ImportError:
    print("   ❌ OpenCV not installed")

try:
    import tensorflow as tf
    print(f"   ✅ TensorFlow: {tf.__version__}")
except ImportError:
    print("   ❌ TensorFlow not installed")

try:
    from keras.models import Model
    print(f"   ✅ Keras: Available")
except ImportError:
    print("   ❌ Keras not available")

try:
    import streamlit as st
    print(f"   ✅ Streamlit: {st.__version__}")
except ImportError:
    print("   ❌ Streamlit not installed")

try:
    import imageio
    print(f"   ✅ ImageIO: {imageio.__version__}")
except ImportError:
    print("   ❌ ImageIO not installed")

# Try loading the predictor
print("\n🤖 Testing LipNet Predictor:")
try:
    from lipnet_predictor import LipNetPredictor
    print("   ✅ Predictor module imported successfully")
    
    # Try creating predictor instances
    if os.path.exists(unseen_path):
        try:
            predictor_unseen = LipNetPredictor(model_type='unseen')
            print("   ✅ Unseen model loaded successfully")
        except Exception as e:
            print(f"   ⚠️  Unseen model error: {str(e)}")
    
    if os.path.exists(overlapped_path):
        try:
            predictor_overlapped = LipNetPredictor(model_type='overlapped')
            print("   ✅ Overlapped model loaded successfully")
        except Exception as e:
            print(f"   ⚠️  Overlapped model error: {str(e)}")

except Exception as e:
    print(f"   ❌ Error: {str(e)}")

print("\n" + "=" * 60)
print("Setup verification complete!")
print("=" * 60)
print("\n💡 To run the app:")
print("   streamlit run app/streamlitapp_lipnet.py")
print("=" * 60)
