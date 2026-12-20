# 👄 LipNet - AI Lip Reading Application

A professional Streamlit web application for lip reading using deep learning. Upload a video and let AI read the lips for you!

## 🌟 Features

- **Video Upload**: Upload your own videos (.mpg, .mp4, .avi)
- **Sample Videos**: Test with pre-loaded sample videos from GRID corpus
- **Real-time Processing**: Watch the AI process lip movements
- **Professional UI**: Modern, gradient-based design with smooth animations
- **Detailed Output**: View both predicted text and raw token outputs
- **Model Information**: Comprehensive details about the LipNet architecture

## 🚀 Quick Start

### Prerequisites

Make sure you have all dependencies installed:

```bash
pip install streamlit tensorflow opencv-python imageio numpy
```

### Running the Application

From the project root directory:

```bash
streamlit run app/streamlitapp.py
```

Or from the app directory:

```bash
cd app
streamlit run streamlitapp.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📂 Project Structure

```
app/
├── streamlitapp.py    # Main Streamlit application
├── modelutil.py       # Model architecture and loading
├── utils.py           # Video processing utilities
└── README.md          # This file
```

## 🎯 How to Use

### Mode 1: Upload Video

1. Select "📤 Upload Video" from the sidebar
2. Click on the upload area and select your video file
3. Wait for the AI to process the video
4. View the prediction and processed lip region

### Mode 2: Sample Videos

1. Select "📁 Sample Videos" from the sidebar
2. Choose a video from the dropdown menu
3. View both the prediction and ground truth

## 🎥 Video Requirements

- **Format**: .mpg, .mp4, or .avi
- **Duration**: Recommended 3 seconds or less
- **Content**: Clear frontal view of lips speaking
- **Resolution**: Standard video resolution (model will crop to lip region)

## 🤖 Model Details

- **Architecture**: 3D CNN + Bidirectional LSTM + CTC
- **Training**: 96 epochs on GRID corpus
- **Input**: 75 frames @ 46x140 pixels (grayscale)
- **Output**: Text prediction from lip movements

### Model Architecture:

1. **3x Conv3D layers** (128, 256, 75 filters)
2. **MaxPooling3D** after each Conv3D
3. **TimeDistributed Flatten**
4. **2x Bidirectional LSTM** (128 units each)
5. **Dropout** (0.5) for regularization
6. **Dense output layer** with softmax

## 🎨 UI Features

- **Gradient Design**: Modern purple gradient theme
- **Responsive Layout**: Works on different screen sizes
- **Progress Indicators**: Visual feedback during processing
- **Information Cards**: Detailed video and model information
- **Expandable Sections**: View raw outputs when needed

## 📊 Technical Details

### Video Processing Pipeline:

1. Video upload/selection
2. Frame extraction (75 frames)
3. Grayscale conversion
4. Lip region cropping (190:236, 80:220)
5. Normalization (mean/std)
6. Model prediction
7. CTC decoding
8. Text output

### Performance:

- **Processing Time**: ~2-5 seconds per video
- **Model Size**: ~30MB
- **GPU**: Optional (CPU works fine for inference)

## 🛠️ Troubleshooting

### Common Issues:

1. **"Model not found" error**
   - Ensure `models/checkpoint` directory exists with trained weights
   - Run the notebook section to download checkpoints

2. **"Video processing failed"**
   - Check video format compatibility
   - Ensure video shows clear frontal lip view
   - Try with sample videos first

3. **"Import errors"**
   - Verify all dependencies are installed
   - Check TensorFlow version (2.10.1 recommended)

## 🔧 Configuration

Edit `streamlitapp.py` to customize:

- Color scheme (CSS in markdown section)
- Video processing parameters (frame count, crop region)
- Model loading path
- UI text and descriptions

## 📝 Credits

- **LipNet Model**: Based on the LipNet architecture
- **Dataset**: GRID audiovisual corpus
- **Framework**: TensorFlow 2.10.1, Streamlit
- **Training**: 96 epochs with CTC loss

## 🚀 Future Enhancements

- [ ] Real-time webcam processing
- [ ] Batch video processing
- [ ] Multiple language support
- [ ] Confidence scores
- [ ] Model comparison (different checkpoints)
- [ ] Export predictions to file

## 📄 License

This project is for educational purposes. Please refer to the main repository for licensing details.

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

---

**Built with ❤️ using Streamlit and TensorFlow**
