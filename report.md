# EO-SAR Binary Change Detection Using U-Net for Building Damage Assessment

---

# 1. Abstract

This project presents a binary change detection framework for identifying damaged and destroyed building regions using pre-event and post-event EO-SAR satellite imagery. A U-Net segmentation architecture with a MobileNetV2 encoder was implemented using PyTorch to perform pixel-wise damage segmentation.

The dataset consisted of paired satellite images along with corresponding binary masks indicating change regions. Preprocessing included image resizing, normalization, binary mask generation, and lightweight data augmentation using horizontal and vertical flips.

Initial experiments were conducted using lightweight architectures to ensure stable training under computational constraints. Multiple experiments were performed, including higher-resolution ResNet18-based models, which demonstrated instability and convergence issues. The final selected model utilized a MobileNetV2 encoder with 128×128 input resolution, providing the best balance between computational efficiency and segmentation performance.

The final model achieved:
- Precision: 0.7519
- Recall: 0.5730
- F1 Score: 0.6503
- IoU Score: 0.4818

Experimental analysis demonstrated that lightweight architectures combined with augmentation strategies produced stable segmentation performance while minimizing overfitting.

---

# 2. Literature Survey

Change detection using satellite imagery is an important problem in remote sensing and disaster management. EO (Electro-Optical) and SAR (Synthetic Aperture Radar) imagery are widely used for monitoring infrastructure damage after natural disasters such as earthquakes, floods, and hurricanes.

Traditional change detection methods relied on image differencing, thresholding, and handcrafted feature extraction techniques. However, these methods struggled to generalize across varying environmental conditions, sensor modalities, and noise present in satellite imagery.

Recent advances in deep learning have significantly improved segmentation and change detection performance. Convolutional Neural Networks (CNNs), particularly encoder-decoder architectures such as U-Net, have become popular for semantic segmentation tasks due to their ability to capture both low-level spatial details and high-level contextual information.

U-Net architecture, originally proposed for biomedical image segmentation, has been widely adopted in remote sensing applications because of its skip connections and efficient localization capabilities. Encoder backbones pretrained on ImageNet improve feature extraction performance and accelerate convergence.

Several studies have explored multimodal fusion of EO and SAR imagery for disaster assessment. EO imagery provides rich visual and texture information, while SAR imagery offers robustness under adverse weather and illumination conditions. Combining these modalities improves the robustness of change detection systems.

Recent approaches have also investigated transformer-based architectures and attention mechanisms for multiscale feature aggregation. However, such architectures often require significantly larger computational resources and training data.

In this project, a lightweight U-Net architecture with MobileNetV2 encoder was selected to balance segmentation performance, computational efficiency, and training stability under limited GPU resources.

---

# 3. Methodology

## 3.1 Dataset Preparation

The dataset consisted of paired pre-event and post-event satellite images along with corresponding segmentation masks representing damaged regions. The dataset was divided into training, validation, and test splits.

The images were provided in TIFF format and contained geospatial metadata. Initial experiments using OpenCV for TIFF loading resulted in memory instability and metadata parsing warnings. To address this issue, the rasterio library was used for stable geospatial image loading.

The segmentation masks were converted into binary format where:
- 0 represented no-change/background regions
- 1 represented damaged or changed regions

---

## 3.2 Preprocessing

Several preprocessing operations were applied before training:

- Image resizing to 128×128 resolution
- Pixel normalization to [0,1] range
- Binary mask conversion
- Channel concatenation of pre-event and post-event images

The pre-event image consisted of RGB channels, while the post-event image was converted into a three-channel representation for consistent tensor dimensions.

The final model input consisted of 6 channels:
- 3 channels from pre-event image
- 3 channels from post-event image

---

## 3.3 Data Augmentation

To improve generalization and reduce overfitting, lightweight augmentation strategies were applied during training:
- Random horizontal flips
- Random vertical flips

These augmentations were particularly useful for satellite imagery due to rotational and spatial invariance in building structures.

---

## 3.4 Model Architecture

A U-Net segmentation architecture was implemented using the segmentation_models_pytorch framework. U-Net was selected due to its strong performance in pixel-wise segmentation tasks and efficient localization capability through skip connections.

The encoder backbone used in the final model was MobileNetV2 pretrained on ImageNet weights. MobileNetV2 was selected because of:
- lower computational complexity
- reduced GPU memory usage
- stable convergence during training

The model configuration was:
- Architecture: U-Net
- Encoder: MobileNetV2
- Input Channels: 6
- Output Classes: 1 (binary segmentation)

---

## 3.5 Loss Function

The dataset exhibited class imbalance due to the dominance of background pixels over damaged regions. To address this issue, a combined loss function was used:
- Binary Cross Entropy Loss (BCE)
- Dice Loss

The final training loss was defined as:

Loss = BCE Loss + Dice Loss

BCE loss improved pixel-wise classification performance, while Dice loss improved segmentation overlap performance under imbalanced conditions.

---

## 3.6 Optimization Strategy

The model was trained using the AdamW optimizer with a learning rate of 1e-4.

Training was performed on Kaggle GPU resources. Multiple experiments were conducted using different architectures and resolutions. Initial higher-resolution experiments using ResNet18 encoders showed unstable convergence and memory limitations.

The final stable configuration used:
- Input Resolution: 128×128
- Batch Size: 1
- Epochs: 15

The best-performing model checkpoint was automatically saved using validation IoU performance.

---

# 4. Experimental Results

## 4.1 Quantitative Results

The final selected model was evaluated on the validation/test split using standard segmentation metrics.

The achieved performance metrics were:

| Metric | Score |
|---|---|
| Precision | 0.7519 |
| Recall | 0.5730 |
| F1 Score | 0.6503 |
| IoU Score | 0.4818 |

The results indicate that the model achieved strong precision performance while maintaining reasonable recall on damaged building regions.

---

## 4.2 Confusion Matrix Analysis

The final confusion matrix obtained from evaluation was:

| Actual / Predicted | No Change | Change |
|---|---|---|
| No Change | 4406495 | 169478 |
| Change | 382753 | 513530 |

The model demonstrated strong background classification capability with a high number of true negatives. False positives were significantly reduced compared to earlier experiments, indicating improved segmentation stability.

However, the model still exhibited moderate false negatives, suggesting that certain damaged regions with weak structural contrast or small spatial extent were difficult to detect accurately.

---

## 4.3 Qualitative Analysis

Visual inspection of prediction outputs showed that the model successfully identified large damaged regions and major building changes. The segmentation masks generally aligned well with ground truth annotations.

The model performed particularly well on:
- large building clusters
- high-contrast damage regions
- clearly separated structures

Failure cases were observed in:
- small buildings
- low-contrast damaged regions
- densely packed urban structures

Prediction outputs also revealed occasional over-segmentation in complex urban regions, which contributed to some false positive detections.

---

## 4.4 Experimental Observations

Multiple experiments were conducted using different architectures and training configurations.

Initial experiments using higher-resolution inputs and ResNet18 encoders resulted in unstable convergence and higher computational overhead. The lightweight MobileNetV2 encoder provided significantly more stable training and improved memory efficiency under Kaggle GPU constraints.

Data augmentation through random flipping improved generalization performance and reduced overfitting during later training epochs.

The best validation performance was observed during intermediate epochs, while later epochs demonstrated signs of overfitting where training IoU improved but validation IoU fluctuated.

---

# 5. Future Work

Several improvements can be explored in future work to further improve EO-SAR change detection performance.

One potential direction is the use of transformer-based segmentation architectures and attention mechanisms for improved multiscale feature extraction. Attention-based fusion between EO and SAR modalities may improve representation learning in complex urban regions.

Higher-resolution training could also improve localization accuracy for small damaged structures. However, this would require additional GPU memory and computational resources.

Advanced augmentation strategies such as random rotations, brightness transformations, and CutMix augmentation may further improve generalization performance.

Additional future directions include:
- multi-scale feature fusion
- semi-supervised learning
- temporal attention mechanisms
- uncertainty estimation
- improved SAR preprocessing techniques

---

# 6. Conclusion

This project presented a binary change detection framework for EO-SAR satellite imagery using a U-Net segmentation architecture with a MobileNetV2 encoder.

The proposed pipeline successfully performed building damage segmentation using paired pre-event and post-event imagery. Stable training was achieved using lightweight architectures, rasterio-based TIFF loading, and augmentation strategies under limited computational resources.

The final model achieved:
- Precision: 0.7519
- Recall: 0.5730
- F1 Score: 0.6503
- IoU Score: 0.4818

Experimental analysis demonstrated the importance of architecture selection, augmentation strategies, and computational tradeoffs in satellite image segmentation tasks.

Overall, the project established a stable and reproducible baseline for EO-SAR binary change detection while providing valuable insights into training stability, overfitting behavior, and lightweight segmentation architectures.