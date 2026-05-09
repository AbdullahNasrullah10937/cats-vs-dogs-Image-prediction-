# 🐱🐶 Cats vs. Dogs Image Classification Using CNNs

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![Colab](https://img.shields.io/badge/Google%20Colab-Supported-f9ab00.svg)

## 📌 Abstract
This project implements an end-to-end binary image classification pipeline designed to distinguish between images of cats and dogs using a custom 4-block Convolutional Neural Network (CNN). The initial dataset was rigorously cleaned to remove 56 corrupted files, leaving **24,944 verified samples**. Spatial and scale augmentations alongside parameter scaling were integrated before feeding the data through an automated abstract feature extraction architecture (CNN), contrasted computationally by traditional Canny Segmentations. Over 10 epochs, utilizing an Adam optimizer and Binary Cross-Entropy loss metrics, the trained network successfully attained an overall accuracy of **84.3%** on the validation split.

---

## 🚀 Features
* **Automated Data Cleaning Script:** Detects and removes corrupted, non-RGB, and extremely small files preventing standard TensorFlow decoder crashes.
* **Classical Computer Vision Integration:** Showcases how traditional Canny Edge Detection isolates structural geometry versus how deep learning constructs abstract feature maps.
* **Memory Efficient Pipelines:** Uses `tf.data.Dataset` batching to ensure the model trains swiftly on standard consumer hardware.
* **Custom CNN Architecture:** A lightweight ~2.33M parameter Convolutional Neural Network heavily regularized with Dropout layers to prevent overfitting.
* **Custom Inference Script:** Allows users to easily upload and predict the class of unseeen images out in the wild.

---

## 📊 Dataset
The model was trained on the famous Microsoft/Kaggle **PetImages** dataset.
* **Raw Size:** ~25,000 images
* **Usable Size (Post-Clean):** 24,944 images (12,472 Cats, 12,472 Dogs)
* **Splits:** 80% Training (19,954 samples) | 20% Validation (4,990 samples)

---

## 🧠 Model Architecture & Pre-processing
**Pre-processing Pipeline:**
1. Spatial Resizing down to `128x128` pixels.
2. Pixel Rescaling mapped from `[0-255]` to `[0.0-1.0]`.
3. Image Augmentations (Random Flips, Rotations up to 15 degrees, and Random Zooms).

**Architecture:** Custom 4-block Sequential CNN 
* **Block 1-4:** Conv2D (32 -> 64 -> 128 -> 128) + MaxPooling2D layers for hierarchical feature extraction.
* **Classifier Head:** Flatten -> Dropout (50%) -> Dense (256, ReLU) -> Dropout (30%) -> Dense (1, Sigmoid).
* **Total Parameters:** ~2.33 Million

---

## 📈 Results

Following 10 epochs of training (~4 minutes total on a Google Colab T4 GPU), the validation results yielded:

| Metric | Cat | Dog | Overall |
| :--- | :--- | :--- | :--- |
| **Precision** | 0.86 | 0.83 | — |
| **Recall** | 0.81 | 0.87 | — |
| **F1-Score** | 0.84 | 0.85 | — |
| **Accuracy** | — | — | **84%** |

### Confusion Matrix (Test Split: 4,990 items)
| | Predicted: Cat | Predicted: Dog |
| :--- | :--- | :--- |
| **Actual: Cat** | 2002 | 457 |
| **Actual: Dog** | 328 | 2203 |

---

## 🛠️ How To Run
The easiest way to run the classification model is via Google Colab.

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/cats-vs-dogs-cnn.git
   cd cats-vs-dogs-cnn
   ```
2. Open `script_colab.ipynb` in **Google Colab**.
3. Ensure runtime is set to **GPU (T4)**: `Runtime > Change runtime type`.
4. Run all cells sequentially. The notebook will prompt you to upload/mount your `PetImages.zip` dataset dynamically.

---

## 🔮 Future Work
To exceed the 84% accuracy barrier, future developments will migrate towards **Transfer Learning**. Integrating pre-trained foundational models like `MobileNetV2` or `ResNet50` alongside a custom classifier head will drastically accelerate convergence and improve feature abstraction on overlapping physiological bounds.

## 📝 License
This project is for educational purposes. Feel free to use and modify the pipelines for your own respective deep learning workflows.
