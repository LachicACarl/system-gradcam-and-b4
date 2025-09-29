# GradCAM Visualization System

A complete system for training deep learning models and visualizing their attention using GradCAM (Gradient-weighted Class Activation Mapping).

## 🏗️ Project Structure

```
📁 system gradcam and b4/
├── 📁 src/                          # Source code
│   ├── 📁 models/                   # Model definitions
│   │   ├── model_definition.py      # DenseNet201 model
│   │   └── __init__.py
│   ├── 📁 gradcam/                  # GradCAM implementation
│   │   ├── gradcam.py               # Core GradCAM algorithm
│   │   ├── image_processing.py      # Image preprocessing
│   │   ├── visualization.py         # Visualization utilities
│   │   └── __init__.py
│   ├── 📁 training/                 # Training pipeline
│   │   └── training_pipeline.py     # Complete training system
│   ├── 📁 api/                      # Web API
│   │   └── server.py                # Flask API server
│   └── 📁 utils/                    # Utility functions
├── 📁 examples/                     # Usage examples
│   └── gradcam_example.py           # GradCAM demo
├── 📁 docs/                         # Documentation
├── 📁 tests/                        # Unit tests
├── 📁 model.onnx/                   # Pre-trained ONNX model
├── 📁 frontend/                     # React frontend (to be created)
└── 📁 .venv/                        # Python virtual environment
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Virtual environment is already configured
# Dependencies are installed in: .venv/
```

### 2. Prepare Your Dataset
```bash
# Run the training pipeline to create sample structure
python src/training/training_pipeline.py

# Add your images to the created folders:
sample_dataset/
├── class_0_cats/
├── class_1_dogs/
└── ... (add 100+ images per class)
```

### 3. Train Your Model
```bash
# Edit src/training/training_pipeline.py and update the data path
# Then run:
python src/training/training_pipeline.py
```

### 4. Test GradCAM
```bash
# After training, test GradCAM visualization:
python examples/gradcam_example.py
```

### 5. Start Web API
```bash
# Start the Flask API server:
python src/api/server.py
```

## 📋 Features

### ✅ Implemented
- **DenseNet201 Transfer Learning Model** - 10-class classifier
- **Complete Training Pipeline** - Automated training with callbacks
- **GradCAM Implementation** - Attention visualization
- **Image Processing** - Preprocessing and augmentation
- **Web API** - REST endpoints for inference
- **Project Structure** - Organized and maintainable code

### 🔄 In Progress
- **Frontend Interface** - React-based web UI
- **Model Optimization** - TensorFlow → ONNX conversion
- **Documentation** - Comprehensive guides

### 📝 TODO
- **Unit Tests** - Comprehensive test coverage
- **Docker Support** - Containerized deployment
- **Model Zoo** - Multiple pre-trained models
- **Batch Processing** - Multiple image inference

## 🛠️ Technology Stack

- **Deep Learning**: TensorFlow/Keras, DenseNet201
- **Computer Vision**: OpenCV, PIL
- **Web Framework**: Flask, Flask-CORS
- **Frontend**: React (to be implemented)
- **Visualization**: Matplotlib, GradCAM
- **Data Processing**: NumPy, Pandas

## 📊 Model Architecture

```
Input (224×224×3)
        ↓
DenseNet201 (Pre-trained, Frozen)
        ↓
Global Average Pooling
        ↓
Flatten Layer
        ↓
Dense(10, softmax) - Custom Classifier
        ↓
Output (10 classes)
```

## 🎯 Usage Examples

### Basic GradCAM Generation
```python
from src.gradcam import make_gradcam_heatmap, get_processed_img, display_gradcam
from src.models import final_model

# Process image
img = get_processed_img('path/to/image.jpg')

# Generate heatmap  
heatmap = make_gradcam_heatmap(img, final_model, 'conv3_block8_2_conv')

# Visualize
display_gradcam(img, heatmap)
```

### Training Custom Model
```python
from src.training.training_pipeline import TrainingPipeline

# Create pipeline
pipeline = TrainingPipeline('path/to/dataset', num_classes=10)

# Run complete training
success = pipeline.run_complete_training('path/to/dataset')
```

## 🔧 Configuration

### Model Parameters
- **Input Size**: 224×224×3 (RGB images)
- **Classes**: 10 (customizable)
- **Architecture**: DenseNet201 + Custom Head
- **Target Layer**: 'conv3_block8_2_conv' (for GradCAM)

### Training Parameters
- **Batch Size**: 32
- **Epochs**: 50 (with early stopping)
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Categorical Crossentropy
- **Validation Split**: 20%

## 📈 Performance

- **Training Time**: ~2-4 hours (depending on dataset size)
- **Inference**: ~100ms per image
- **Model Size**: ~80MB (trained model)
- **Memory Usage**: ~2GB GPU / 4GB RAM

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 References

- [GradCAM Paper](https://arxiv.org/abs/1610.02391)
- [DenseNet Paper](https://arxiv.org/abs/1608.06993)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Applications](https://keras.io/api/applications/)

---

**Made with ❤️ for explainable AI and computer vision research**