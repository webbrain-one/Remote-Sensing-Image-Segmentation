

# Remote Sensing Image Segmentation

## Description
This repository contains a collection of deep learning architectures tailored for semantic segmentation of remote sensing imagery. Built with TensorFlow/Keras, the project integrates multi-scale feature aggregation and attention mechanisms to improve segmentation accuracy for complex aerial and satellite scenes. It includes several novel backbone-agnostic modules, custom attention layers, and a complete inference pipeline.

## Implemented Architectures
- **`ACFResnet50.py`**: ResNet50 backbone integrated with an Adaptive Context Fusion (ACF) module and Atrous Spatial Pyramid Pooling (ASPP).
- **`CFAMNet.py`**: ResNet-based model featuring Modified ASPP (MASPP) and Class-wise Feature Attention Modules (CFAM).
- **`CFAMNetxception.py`**: Xception-based variant combining ASPP and CFAM for efficient high-resolution feature extraction.
- **`CFAMNASPP.py` & `CFAMNATT.py`**: Experimental ResNet variants exploring different NASPP/ASPP configurations with CFAM attention.
- **`DAUNET.py`**: U-Net architecture enhanced with Position-wise (PAM) and Channel-wise (CAM) attention modules for hierarchical feature refinement.

## Key Components
- **`attention.py`**: Custom Keras layers implementing `PAM` and `CAM` for spatial and channel-wise feature recalibration.
- **`dice_loss.py`**: A beta-weighted Dice loss function designed to mitigate class imbalance, a common challenge in remote sensing datasets.
- **`predict.py`**: Production-ready inference script handling image loading, model prediction, inverse class mapping, and color-coded result visualization.

## Installation
The project is developed using TensorFlow 2.x (with `tf.compat.v1` compatibility mode) and standard scientific computing libraries.

```bash
# Clone the repository
git clone https://github.com/zhiminwang1/Remote-Sensing-Image-Segmentation.git
cd Remote-Sensing-Image-Segmentation

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install tensorflow==2.10.0 opencv-python scikit-learn pillow tqdm numpy
```

## Usage

### 1. Model Instantiation
Each model can be instantiated by importing its corresponding module. The models accept `height`, `width`, `channel`, and `classes` as parameters.

```python
from CFAMNet import cfam_resnet
from CFAMNetxception import cfam_xception
from ACFResnet50 import acf_resnet50
from DAUNET import da_unet

# Example: Initialize CFAMNet (ResNet152 blocks)
height, width, channel, classes = 512, 512, 3, 6
model = cfam_resnet(height, width, channel, classes, blocks=[3, 4, 23, 3])
model.summary()
```

### 2. Inference & Prediction
The repository provides a ready-to-use prediction pipeline in `predict.py`. Before running, configure the following parameters in the script:

```python
# predict.py
img_path = './test3/images/'          # Directory containing test images (.png/.tif/.jpg)
image_size = 128                      # Target size for inference
dir = './models/cfamnetxception.h5'   # Path to trained weights
output_path = './test3/cfamnetxception/' # Directory to save predictions
```

Run the inference pipeline:
```bash
python predict.py
```
The script will automatically scan the `img_path`, load the model, perform batch predictions, map output indices to semantic classes, apply a predefined color map, and save the results as PNG files in `output_path`.

### 3. Loading Trained Models
Due to custom layers and loss functions, models must be loaded with registered custom objects:

```python
from tensorflow.keras.models import load_model
from attention import PAM, CAM
from dice_loss import dice_loss

custom_objects = {
    'PAM': PAM,
    'CAM': CAM,
    'dice_loss': dice_loss
}

model = load_model('path/to/model.h5', custom_objects=custom_objects)
```

## Supported Segmentation Classes
The prediction script maps output channel indices to the following remote sensing classes:
| Index | Class      | Color (BGR) |
|-------|------------|-------------|
| `0`   | Other      | Black       |
| `29`  | Water      | Blue        |
| `76`  | Building   | Red         |
| `150` | Cropland   | Green       |
| `179` | Forest     | Cyan        |
| `226` | Grassland  | Yellow      |

*(Note: If your dataset uses different label indices, update the `classes` list and `labelencoder` in `predict.py` accordingly.)*

## Notes
- The codebase uses `tf.compat.v1.disable_eager_execution()` to ensure compatibility with certain older Keras graph operations and third-party dependencies.
- For optimal results, ensure input images are preprocessed to match the training dimensions and color space.
