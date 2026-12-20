# 🎯 LipNet Advanced Predictor - Dual Model Architecture

This implementation uses the **original LipNet architecture** with two pre-trained models for lip reading:

## 🔥 Key Features

### Two Specialized Models

1. **🔴 Unseen Speaker Model (`unseen-weights178.h5`)**
   - Trained for **178 epochs**
   - Optimized for **speakers not seen during training**
   - Better **generalization** to new people
   - Use case: Real-world applications with diverse users

2. **🔵 Overlapped Speaker Model (`overlapped-weights368.h5`)**
   - Trained for **368 epochs**
   - Optimized for **speakers present in training data**
   - **Higher accuracy** on known speakers
   - Use case: Controlled environments with registered users

### Comparison Mode
- **⚡ Run both models simultaneously**
- **Compare predictions** side-by-side
- **Understand model behavior** on different speaker types

## 🏗️ Architecture

### LipNet Model (Original Implementation)

```
Input (75 frames x 100x50 RGB)
    ↓
[3D CNN Block 1] → 32 filters (3x5x5) → MaxPool → Dropout(0.5)
    ↓
[3D CNN Block 2] → 64 filters (3x5x5) → MaxPool → Dropout(0.5)
    ↓
[3D CNN Block 3] → 96 filters (3x3x3) → MaxPool → Dropout(0.5)
    ↓
[TimeDistributed Flatten]
    ↓
[Bidirectional GRU] → 256 units (forward + backward = 512)
    ↓
[Bidirectional GRU] → 256 units (forward + backward = 512)
    ↓
[Dense Layer] → 28 classes (a-z + space + CTC blank)
    ↓
[Softmax Activation]
    ↓
[CTC Decoding] → Text Output
```

### Key Components

1. **3D Convolutional Layers**
   - Process spatial and temporal features
   - Capture lip movement patterns
   - ZeroPadding for boundary handling

2. **Bidirectional GRU**
   - Learn temporal dependencies
   - Forward and backward context
   - 512 total hidden units per layer

3. **CTC Loss**
   - Alignment-free training
   - Handles variable-length sequences
   - Beam search or greedy decoding

## 📂 File Structure

```
app/
├── lipnet_predictor.py          # Main predictor implementation
├── streamlitapp_lipnet.py       # Advanced Streamlit UI
└── LIPNET_IMPLEMENTATION.md     # This file

LipNet/evaluation/models/
├── unseen-weights178.h5         # Unseen speaker model
└── overlapped-weights368.h5     # Overlapped speaker model
```

## 🚀 Usage

### Basic Prediction

```python
from lipnet_predictor import LipNetPredictor

# Initialize predictor
predictor = LipNetPredictor(model_type='unseen')

# Predict from video
text, mouth_frames = predictor.predict_video('path/to/video.mp4')
print(f"Prediction: {text}")
```

### Using Both Models

```python
# Unseen speaker model
predictor_unseen = LipNetPredictor(model_type='unseen')
text_unseen, _ = predictor_unseen.predict_video('video.mp4')

# Overlapped speaker model
predictor_overlapped = LipNetPredictor(model_type='overlapped')
text_overlapped, _ = predictor_overlapped.predict_video('video.mp4')

# Compare
print(f"Unseen Model: {text_unseen}")
print(f"Overlapped Model: {text_overlapped}")
```

### Running the Streamlit App

```bash
streamlit run app/streamlitapp_lipnet.py
```

## 🎨 Streamlit UI Features

### Model Selection
- **Single Model Mode**: Use one model for prediction
- **Comparison Mode**: Run both models and compare results
- **Visual badges**: Color-coded model indicators

### Video Processing
- **Upload support**: MP4, AVI, MPG formats
- **Mouth region extraction**: Automatic lip detection
- **Frame preprocessing**: Normalization, resizing, padding
- **Animation display**: Visualize processed mouth regions

### Results Display
- **Side-by-side comparison**: When using both models
- **Confidence indicators**: Visual feedback on predictions
- **Frame-by-frame visualization**: See what the model sees

## 🔧 Technical Details

### Video Processing Pipeline

1. **Frame Extraction**
   ```python
   frames = load_video_frames(video_path)  # Load all frames
   ```

2. **Mouth Region Detection**
   ```python
   mouth_frames = extract_mouth_region(frames)  # 100x50 region
   ```

3. **Preprocessing**
   ```python
   processed = preprocess_frames(mouth_frames)  # Normalize, pad to 75 frames
   ```

4. **Prediction**
   ```python
   y_pred = model.predict(processed)  # Get softmax outputs
   text = decode_prediction(y_pred)   # CTC decode
   ```

### Model Input Requirements

- **Frames**: 75 frames (padded/trimmed automatically)
- **Resolution**: 100 (width) x 50 (height)
- **Channels**: 3 (RGB)
- **Format**: Channels last (T x W x H x C)
- **Normalization**: [0, 1] range

### Output Format

- **Character set**: a-z (lowercase) + space
- **CTC blank**: Index 27
- **Space**: Index 26
- **Letters**: Indices 0-25 (a-z)

## 📊 Model Performance

### Unseen Speaker Model
- **Training**: 178 epochs
- **Dataset**: Speakers not in test set
- **Strength**: Generalization
- **Use case**: New speakers, diverse population

### Overlapped Speaker Model
- **Training**: 368 epochs
- **Dataset**: Same speakers in training and test
- **Strength**: Accuracy on known speakers
- **Use case**: Registered users, controlled environment

## 🎯 When to Use Which Model

### Use Unseen Model When:
- ✅ Working with new/unknown speakers
- ✅ Need good generalization
- ✅ Diverse user base
- ✅ Real-world deployment

### Use Overlapped Model When:
- ✅ Working with registered users
- ✅ Need maximum accuracy
- ✅ Controlled environment
- ✅ Limited user base

### Use Both Models When:
- ✅ Evaluating model performance
- ✅ Comparing predictions
- ✅ Building ensemble systems
- ✅ Research and analysis

## 🔬 Advanced Features

### Face Detection (Optional)
```python
predictor = LipNetPredictor(
    model_type='unseen',
    face_predictor_path='shape_predictor_68_face_landmarks.dat'
)
```

With face detection:
- More accurate mouth region extraction
- Better alignment
- Handles variable face positions

### Custom Decoding
```python
# Greedy decoding (faster)
text = decode_prediction(y_pred, input_length)

# Beam search decoding (more accurate)
# Implemented in original LipNet decoder
```

## 🐛 Troubleshooting

### Model Not Found
```python
# Check model paths
LipNet/evaluation/models/unseen-weights178.h5
LipNet/evaluation/models/overlapped-weights368.h5
```

### Video Processing Errors
- Ensure video has clear frontal lip view
- Check video format (MP4, AVI, MPG)
- Verify video is readable by OpenCV

### Low Quality Predictions
- Use frontal, well-lit videos
- Ensure clear lip movements
- Try both models for comparison
- Consider face detection for better extraction

## 📚 References

1. **Original LipNet Paper**: "LipNet: End-to-End Sentence-level Lipreading" (2016)
2. **Architecture**: 3D CNN + Bidirectional GRU + CTC
3. **Dataset**: GRID audiovisual corpus
4. **Training**: Unseen (178 epochs), Overlapped (368 epochs)

## 🚀 Future Enhancements

- [ ] Real-time webcam support
- [ ] Language model integration
- [ ] Ensemble predictions
- [ ] Confidence scoring
- [ ] Multi-language support
- [ ] Speaker adaptation

## 💡 Tips for Best Results

1. **Video Quality**: Use high-resolution, frontal videos
2. **Lighting**: Ensure good lighting on face/lips
3. **Duration**: 1-3 seconds optimal
4. **Speaker**: Clear, exaggerated lip movements help
5. **Model Choice**: Try both and compare
6. **Preprocessing**: Face detection improves accuracy

---

**Built by studying the original LipNet codebase**
**Implements dual-model architecture for comprehensive lip reading**
