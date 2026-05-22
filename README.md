# Forest Segmentation with Multi-Model Deep Learning

This repository contains a Deep Learning project dedicated to segmenting forest coverage from high-resolution satellite imagery. It implements and compares four state-of-the-art semantic segmentation models using **TensorFlow / Keras** and the `segmentation-models` library.

---

## 🚀 Key Features

* **Efficient Data Pipeline**: Built using the `tf.data` API, leveraging asynchronous prefetching, mapping, and caching to ensure optimal GPU utilization.
* **Mixed Precision Training**: Configured with `mixed_float16` policy, enabling faster training and lower memory consumption on modern NVIDIA GPUs.
* **Real-time Data Augmentation**: Implements random horizontal/vertical flips and 90-degree rotations to enhance model robustness and prevent overfitting.
* **Multi-Model Comparison**: Evaluates and benchmarks four different architectures, all sharing a pre-trained **ResNet-34** backbone:
  1. **U-Net**
  2. **LinkNet**
  3. **FPN** (Feature Pyramid Network)
  4. **PSPNet** (Pyramid Scene Parsing Network)
* **Optimized Loss & Metrics**: Models are compiled with a joint **Binary Cross-Entropy & Dice Loss** (`bce_dice_loss`), tracking **IoU Score** (Jaccard Index) and **F1-Score** (Dice Coefficient).

---

## 📁 Repository Structure

```text
.
├── Segmentacion_Bosques_MultiModel.ipynb    # Main notebook: trains and evaluates U-Net, LinkNet, FPN, and PSPNet.
├── Segmentacion_Bosques_Optimizado.ipynb     # Optimized/copied version for further experiments.
├── .gitignore                                # Excludes local datasets and system files.
├── README.md                                 # Project documentation (this file).
│
│  # NOTE: The directories below are ignored by git to keep the repository lightweight.
├── images/                                   # Raw satellite images (*_sat_*.jpg)
├── masks/                                    # Ground truth binary masks (*_mask_*.jpg)
└── meta_data.csv                             # Dataset metadata linking images and masks
```

---

## 🛠️ Requirements & Installation

1. **Clone the repository** (locally or onto your server):
   ```bash
   git clone https://github.com/your-username/forest-segmentation-multimodel.git
   cd forest-segmentation-multimodel
   ```

2. **Install the required dependencies**:
   ```bash
   pip install tensorflow numpy opencv-python matplotlib pandas scikit-learn segmentation-models
   ```
   *Note: Make sure your system has CUDA and cuDNN configured if you plan to use a GPU.*

---

## 🖥️ How to Run

1. Place your dataset under `images/` and `masks/` folders inside the root directory.
2. Ensure that image filenames match mask filenames (e.g., image `10452_sat_08.jpg` corresponding to mask `10452_mask_08.jpg`).
3. Open and run the notebooks in Jupyter:
   ```bash
   jupyter notebook Segmentacion_Bosques_MultiModel.ipynb
   ```

---

## 📊 Training Specifications

* **Input Image Size**: $288 \times 288$ pixels
* **Batch Size**: 16
* **Epochs**: 50 (with Early Stopping patience of 12 epochs)
* **Backbone**: `resnet34` (pre-trained on ImageNet)
* **Optimization**: Adam optimizer with a learning rate of $1e-4$
