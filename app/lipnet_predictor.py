"""
LipNet Predictor - Advanced lip reading using the original LipNet architecture
Supports both seen (overlapped) and unseen speaker models
"""

import os
import numpy as np
import cv2
import h5py  # Required for loading HDF5 weights
from keras.models import Model
from keras.layers import Input, Conv3D, MaxPooling3D, ZeroPadding3D
from keras.layers import Dense, Activation, Dropout, Flatten, Lambda
from keras.layers import Bidirectional, TimeDistributed, GRU, SpatialDropout3D, BatchNormalization
from keras.optimizers import Adam
from keras import backend as K
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False

class LipNetModel:
    """
    LipNet model architecture based on the original implementation
    Uses 3D CNNs + Bidirectional GRU + CTC loss
    """
    def __init__(self, img_c=3, img_w=100, img_h=50, frames_n=75, output_size=28, absolute_max_string_len=32):
        self.img_c = img_c
        self.img_w = img_w
        self.img_h = img_h
        self.frames_n = frames_n
        self.output_size = output_size
        self.absolute_max_string_len = absolute_max_string_len
        self.model = None
        self.prediction_model = None
        self.build()

    def build(self):
        """Build the complete LipNet model architecture with CTC layers
        Architecture matches exactly with saved h5 weights:
        - Uses BatchNormalization instead of inline activation
        - Uses SpatialDropout3D instead of regular Dropout
        - Exact layer names: zero1, conv1, batc1, actv1, spatial_dropout3d_1, max1, etc.
        """
        if K.image_data_format() == 'channels_first':
            input_shape = (self.img_c, self.frames_n, self.img_w, self.img_h)
        else:
            input_shape = (self.frames_n, self.img_w, self.img_h, self.img_c)

        # Main input
        input_data = Input(name='the_input', shape=input_shape, dtype='float32')

        # First 3D Convolutional Block
        zero1 = ZeroPadding3D(padding=(1, 2, 2), name='zero1')(input_data)
        conv1 = Conv3D(32, (3, 5, 5), strides=(1, 2, 2), kernel_initializer='he_normal', name='conv1')(zero1)
        batc1 = BatchNormalization(name='batc1')(conv1)
        actv1 = Activation('relu', name='actv1')(batc1)
        spdr1 = SpatialDropout3D(0.5, name='spatial_dropout3d_1')(actv1)
        maxp1 = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name='max1')(spdr1)

        # Second 3D Convolutional Block
        zero2 = ZeroPadding3D(padding=(1, 2, 2), name='zero2')(maxp1)
        conv2 = Conv3D(64, (3, 5, 5), strides=(1, 1, 1), kernel_initializer='he_normal', name='conv2')(zero2)
        batc2 = BatchNormalization(name='batc2')(conv2)
        actv2 = Activation('relu', name='actv2')(batc2)
        spdr2 = SpatialDropout3D(0.5, name='spatial_dropout3d_2')(actv2)
        maxp2 = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name='max2')(spdr2)

        # Third 3D Convolutional Block
        zero3 = ZeroPadding3D(padding=(1, 1, 1), name='zero3')(maxp2)
        conv3 = Conv3D(96, (3, 3, 3), strides=(1, 1, 1), kernel_initializer='he_normal', name='conv3')(zero3)
        batc3 = BatchNormalization(name='batc3')(conv3)
        actv3 = Activation('relu', name='actv3')(batc3)
        spdr3 = SpatialDropout3D(0.5, name='spatial_dropout3d_3')(actv3)
        maxp3 = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name='max3')(spdr3)

        # Flatten temporal features
        resh1 = TimeDistributed(Flatten(), name='time_distributed_1')(maxp3)

        # Bidirectional GRU layers
        gru_1 = Bidirectional(GRU(256, return_sequences=True, kernel_initializer='Orthogonal'), 
                             merge_mode='concat', name='bidirectional_1')(resh1)
        gru_2 = Bidirectional(GRU(256, return_sequences=True, kernel_initializer='Orthogonal'), 
                             merge_mode='concat', name='bidirectional_2')(gru_1)

        # Output layer
        dense1 = Dense(self.output_size, kernel_initializer='he_normal', name='dense1')(gru_2)
        y_pred = Activation('softmax', name='softmax')(dense1)

        # CTC inputs for training model (needed to match saved weights)
        labels = Input(name='the_labels', shape=[self.absolute_max_string_len], dtype='float32')
        input_length = Input(name='input_length', shape=[1], dtype='int64')
        label_length = Input(name='label_length', shape=[1], dtype='int64')

        # CTC loss layer
        def ctc_lambda_func(args):
            y_pred, labels, input_length, label_length = args
            return K.ctc_batch_cost(labels, y_pred, input_length, label_length)

        loss_out = Lambda(ctc_lambda_func, output_shape=(1,), name='ctc')([y_pred, labels, input_length, label_length])

        # Build training model (for loading weights)
        self.model = Model(inputs=[input_data, labels, input_length, label_length], outputs=loss_out)
        
        # Build prediction model (for inference)
        self.prediction_model = Model(inputs=input_data, outputs=y_pred)

    def load_weights(self, weight_path):
        """Load pre-trained weights into the full model"""
        # Now that architecture matches exactly, load directly
        self.model.load_weights(weight_path)
        
    def predict(self, input_data):
        """Make prediction on input video data"""
        return self.prediction_model.predict(input_data)


class VideoProcessor:
    """
    Video processing class for extracting and preprocessing lip regions
    """
    def __init__(self, face_predictor_path=None):
        self.face_predictor_path = face_predictor_path
        self.detector = None
        self.predictor = None
        
        if DLIB_AVAILABLE and face_predictor_path and os.path.exists(face_predictor_path):
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(face_predictor_path)
    
    def load_video_frames(self, video_path):
        """Load frames from video file"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        cap.release()
        return np.array(frames)
    
    def extract_mouth_region(self, frames):
        """Extract mouth region from frames using dlib face detection"""
        MOUTH_WIDTH = 100
        MOUTH_HEIGHT = 50
        HORIZONTAL_PAD = 0.19
        
        if self.detector is None or self.predictor is None:
            # Fallback: simple center crop
            return self.simple_mouth_crop(frames)
        
        normalize_ratio = None
        mouth_frames = []
        
        for frame in frames:
            dets = self.detector(frame, 1)
            shape = None
            
            for k, d in enumerate(dets):
                shape = self.predictor(frame, d)
            
            if shape is None:
                # If face not detected, use center crop
                mouth_frames.append(self.center_crop(frame, MOUTH_WIDTH, MOUTH_HEIGHT))
                continue
            
            # Get mouth landmark points (points 48-67)
            mouth_points = []
            for i, part in enumerate(shape.parts()):
                if i < 48:
                    continue
                mouth_points.append((part.x, part.y))
            
            np_mouth_points = np.array(mouth_points)
            mouth_centroid = np.mean(np_mouth_points[:, :2], axis=0)
            
            if normalize_ratio is None:
                mouth_left = np.min(np_mouth_points[:, 0]) * (1.0 - HORIZONTAL_PAD)
                mouth_right = np.max(np_mouth_points[:, 0]) * (1.0 + HORIZONTAL_PAD)
                normalize_ratio = MOUTH_WIDTH / float(mouth_right - mouth_left)
            
            # Resize frame
            new_h = int(frame.shape[0] * normalize_ratio)
            new_w = int(frame.shape[1] * normalize_ratio)
            resized_img = cv2.resize(frame, (new_w, new_h))
            
            mouth_centroid_norm = mouth_centroid * normalize_ratio
            
            # Crop mouth region
            mouth_l = int(mouth_centroid_norm[0] - MOUTH_WIDTH / 2)
            mouth_r = int(mouth_centroid_norm[0] + MOUTH_WIDTH / 2)
            mouth_t = int(mouth_centroid_norm[1] - MOUTH_HEIGHT / 2)
            mouth_b = int(mouth_centroid_norm[1] + MOUTH_HEIGHT / 2)
            
            # Ensure crop is within bounds
            mouth_l = max(0, mouth_l)
            mouth_r = min(resized_img.shape[1], mouth_r)
            mouth_t = max(0, mouth_t)
            mouth_b = min(resized_img.shape[0], mouth_b)
            
            mouth_crop = resized_img[mouth_t:mouth_b, mouth_l:mouth_r]
            
            # Ensure correct size
            mouth_crop = cv2.resize(mouth_crop, (MOUTH_WIDTH, MOUTH_HEIGHT))
            mouth_frames.append(mouth_crop)
        
        return np.array(mouth_frames)
    
    def center_crop(self, frame, width, height):
        """Simple center crop for fallback"""
        h, w = frame.shape[:2]
        start_x = max(0, (w - width) // 2)
        start_y = max(0, (h - height) // 2)
        crop = frame[start_y:start_y+height, start_x:start_x+width]
        return cv2.resize(crop, (width, height))
    
    def simple_mouth_crop(self, frames):
        """Simple mouth region extraction without face detection"""
        MOUTH_WIDTH = 100
        MOUTH_HEIGHT = 50
        
        mouth_frames = []
        for frame in frames:
            # Assume mouth is in lower half, centered
            h, w = frame.shape[:2]
            center_x = w // 2
            center_y = int(h * 0.7)  # 70% down the frame
            
            start_x = max(0, center_x - MOUTH_WIDTH // 2)
            start_y = max(0, center_y - MOUTH_HEIGHT // 2)
            
            crop = frame[start_y:start_y+MOUTH_HEIGHT, start_x:start_x+MOUTH_WIDTH]
            crop = cv2.resize(crop, (MOUTH_WIDTH, MOUTH_HEIGHT))
            mouth_frames.append(crop)
        
        return np.array(mouth_frames)
    
    def preprocess_frames(self, frames, target_frames=75):
        """Preprocess frames: pad/trim to target length, normalize, format"""
        # Pad or trim to target length
        current_frames = len(frames)
        
        if current_frames < target_frames:
            # Pad with zeros
            padding = np.zeros((target_frames - current_frames, 
                              frames.shape[1], frames.shape[2], frames.shape[3]), 
                              dtype=frames.dtype)
            frames = np.concatenate([frames, padding], axis=0)
        elif current_frames > target_frames:
            # Trim
            frames = frames[:target_frames]
        
        # Swap axes to W x H x C format
        processed_frames = []
        for frame in frames:
            frame = frame.swapaxes(0, 1)  # H x W x C -> W x H x C
            if len(frame.shape) < 3:
                frame = np.expand_dims(frame, axis=-1)
            processed_frames.append(frame)
        
        frames = np.array(processed_frames)  # T x W x H x C
        
        # Normalize to [0, 1]
        frames = frames.astype(np.float32) / 255.0
        
        return frames


class LipNetPredictor:
    """
    Main predictor class that combines model and video processing
    """
    def __init__(self, model_type='unseen', face_predictor_path=None):
        """
        Initialize predictor
        Args:
            model_type: 'unseen' or 'overlapped' (seen speakers)
            face_predictor_path: Path to dlib face landmark predictor
        """
        self.model_type = model_type
        self.model = LipNetModel(img_c=3, img_w=100, img_h=50, frames_n=75, output_size=28)
        self.video_processor = VideoProcessor(face_predictor_path)
        
        # Load appropriate weights
        base_path = os.path.dirname(os.path.abspath(__file__))
        
        if model_type == 'unseen':
            weight_path = os.path.join(base_path, '..', 'LipNet', 'evaluation', 
                                      'models', 'unseen-weights178.h5')
        else:  # overlapped
            weight_path = os.path.join(base_path, '..', 'LipNet', 'evaluation',
                                      'models', 'overlapped-weights368.h5')
        
        weight_path = os.path.normpath(weight_path)
        
        if os.path.exists(weight_path):
            self.model.load_weights(weight_path)
        else:
            raise FileNotFoundError(f"Model weights not found at: {weight_path}")
    
    def predict_video(self, video_path):
        """
        Predict lip reading from video file
        Returns: (predicted_text, confidence)
        """
        # Load and process video
        frames = self.video_processor.load_video_frames(video_path)
        
        if len(frames) == 0:
            raise ValueError("No frames extracted from video")
        
        # Extract mouth region
        mouth_frames = self.video_processor.extract_mouth_region(frames)
        
        # Preprocess
        processed_frames = self.video_processor.preprocess_frames(mouth_frames)
        
        # Add batch dimension
        input_data = np.expand_dims(processed_frames, axis=0)
        
        # Predict
        y_pred = self.model.predict(input_data)
        
        # Decode prediction
        input_length = np.array([processed_frames.shape[0]])
        decoded_text = self.decode_prediction(y_pred, input_length)
        
        return decoded_text, mouth_frames
    
    def decode_prediction(self, y_pred, input_length):
        """Decode CTC output to text"""
        # Use Keras CTC decode
        decoded = K.ctc_decode(y_pred, input_length, greedy=True, beam_width=200, top_paths=1)
        
        # Get the decoded sequence
        decoded_dense = K.get_value(decoded[0][0])
        
        # Convert to text
        text = self.labels_to_text(decoded_dense[0])
        
        return text
    
    @staticmethod
    def labels_to_text(labels):
        """Convert label indices to text"""
        text = ''
        for c in labels:
            if c >= 0 and c < 26:
                text += chr(c + ord('a'))
            elif c == 26:
                text += ' '
        return text
