# LipNet: Deep Learning Lip Reading Model

A deep learning model that performs automatic lip reading from video sequences using a combination of 3D Convolutional Neural Networks and Bidirectional LSTMs with CTC loss.

## Overview

This project implements a LipNet model capable of reading lips from video sequences and predicting the spoken text. The model uses spatiotemporal features extracted from mouth region videos to perform sequence-to-sequence prediction.

## Features

- **Video Processing**: Extracts and preprocesses mouth region frames from video files
- **Deep Neural Network**: Combines 3D CNNs for spatial-temporal feature extraction with Bidirectional LSTMs for sequence modeling
- **CTC Loss**: Uses Connectionist Temporal Classification for sequence alignment
- **Real-time Prediction**: Can predict text from video inputs
- **Visualization**: Includes tools to visualize predictions and create lip animation GIFs

## Architecture

The model architecture consists of:

1. **3D Convolutional Layers**: 
   - Three Conv3D layers (128, 256, 75 filters) with ReLU activation
   - MaxPooling3D layers for spatial downsampling
   
2. **Recurrent Layers**:
   - Two Bidirectional LSTM layers (128 units each)
   - Dropout (0.5) for regularization
   
3. **Output Layer**:
   - Dense layer with softmax activation
   - Outputs character probabilities over vocabulary

**Input Shape**: (75 frames, 46 height, 140 width, 1 channel)  
**Output**: Character sequence predictions

## Requirements

```
tensorflow
opencv-python
matplotlib
imageio
gdown
numpy
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/swarupecenits/Lip-Reading-Model.git
cd Lip-Reading-Model
```

2. Install dependencies:
```bash
pip install opencv-python matplotlib imageio gdown tensorflow numpy
```

3. Download the dataset (automatically handled in the notebook):
- The notebook uses gdown to download video data and pre-trained checkpoints from Google Drive

## Dataset

The model is trained on the GRID corpus dataset containing:
- Video files (.mpg) of speakers
- Alignment files (.align) with phoneme-level timestamps
- Focus on mouth region (190:236, 80:220 pixels)
- 75 frames per video sequence

## Usage

### Training the Model

1. Open `LipNet.ipynb` in Jupyter Notebook or VS Code
2. Run the cells sequentially to:
   - Download and prepare the dataset
   - Build the data pipeline
   - Train the model (100 epochs with callbacks)

### Making Predictions

```python
# Load a video
sample = load_data(tf.convert_to_tensor('./data/s1/video.mpg'))

# Predict
yhat = model.predict(tf.expand_dims(sample[0], axis=0))
decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75], greedy=True)[0][0].numpy()

# Display prediction
prediction = tf.strings.reduce_join([num_to_char(word) for word in decoded[0]])
```

### Using the Streamlit App

The project includes a Streamlit web application for easy inference:

```bash
cd app
streamlit run streamlitapp.py
```

## Model Training

The model uses:
- **Optimizer**: Adam (learning rate: 0.0001)
- **Loss Function**: CTC Loss
- **Callbacks**: 
  - ModelCheckpoint for saving best weights
  - LearningRateScheduler (exponential decay after epoch 30)
  - ProduceExample for visualization during training
- **Training Split**: 450 samples for training, remaining for testing

## Project Structure

```
Lip-Reading/
├── LipNet.ipynb              # Main training notebook
├── README.md                 # Project documentation
├── model.weights.h5          # Trained model weights
├── Model sequential_1.txt    # Model architecture summary
├── app/
│   ├── streamlitapp.py      # Streamlit web interface
│   ├── modelutil.py         # Model utility functions
│   └── utils.py             # Helper functions
└── data/                    # Dataset directory (auto-downloaded)
```

## Key Functions

- `load_video()`: Loads and preprocesses video frames
- `load_alignments()`: Loads ground truth text from alignment files
- `load_data()`: Combines video and alignment loading
- `CTCLoss()`: Custom CTC loss function for training
- `ProduceExample`: Callback for displaying predictions during training

## Results

The model learns to predict text sequences from silent video of lips, achieving reasonable accuracy on the GRID corpus dataset. Example predictions are displayed during training to monitor progress.

## Vocabulary

The model supports the following characters:
```
a-z (lowercase letters)
' ? ! (punctuation)
0-9 (digits)
space
```

## Future Improvements

- [ ] Implement attention mechanism
- [ ] Add support for longer sequences
- [ ] Expand vocabulary and language support
- [ ] Improve real-time processing speed
- [ ] Add model quantization for deployment

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Based on the LipNet architecture
- GRID corpus dataset for lip reading research
- TensorFlow and Keras frameworks

## Author

**swarupecenits**

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
