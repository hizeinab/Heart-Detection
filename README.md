# Heart Detection — Bounding-Box Regression on Chest X-Rays

**Goal:** given a chest X-ray (DICOM), predict a bounding box `(x0, y0, x1, y1)` that
tightly encloses the heart.

**Approach:** this is *regression*, not classification — the model outputs 4 continuous
numbers instead of a class label. We fine-tune a ResNet18 (pretrained on ImageNet) with
its final layer replaced by a 4-output linear head, trained with MSE loss against the
ground-truth box coordinates.

**Pipeline:**
1. Explore the raw DICOM images and heart-bbox labels
2. Preprocess: resize to 224×224, normalize, split train/val, cache to disk as `.npy`
3. Build a `Dataset` that loads an image + box and (for training) augments both together
4. Define the model (ResNet18 backbone + PyTorch Lightning training loop)
5. Train, monitoring loss in TensorBoard
6. Evaluate with IoU (Intersection-over-Union), the standard detection metric
7. Visualize predictions against ground truth

> **Note on data:** this uses the images from Kaggle's
> [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge),
> but the heart bounding boxes in `rsna_heart_detection.csv` are **not** part of that
> competition — they're a separate annotation file we already have from the course "Deep Learning With PyTorch for Medical
> Image Analysis" by Udemy.

<img width="1189" height="390" alt="image" src="https://github.com/user-attachments/assets/ca8517b1-4984-4d7c-81d7-da4d991ac5d9" />

<img width="404" height="427" alt="image" src="https://github.com/user-attachments/assets/8c781224-5bcd-4876-9d13-894efef27bb6" />


