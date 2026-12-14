# COVID-19 Detection from Chest X-Ray Radiographs

## Overview
A deep learning medical imaging classification pipeline built with PyTorch to detect COVID-19 and pneumonia patterns from chest X-ray scans. This project demonstrates automated radiographic screening to assist in rapid triage and diagnostic decision support.

## Dataset & Input Pipeline
- **Sources:** COVID-19 Radiography Database & Chest X-Ray Images (Pneumonia)
- **Image Preprocessing:** Standardized resizing, normalization, and data augmentation transforms using `torchvision.transforms` for robust generalization across clinical scan variations.

## Workflow & Architecture
1. **Data Loading & Splits:** Organized multi-class chest radiograph directories into training and validation loaders with batched GPU acceleration.
2. **Model Architecture:** Implemented a Convolutional Neural Network (CNN) / transfer learning backbone in PyTorch tailored for medical feature extraction.
3. **Training & Validation:** Optimized cross-entropy loss using adaptive gradient descent, tracking training/validation loss convergence and classification accuracy across epochs.

## Tech Stack
`Python` • `PyTorch` • `Torchvision` • `NumPy` • `Matplotlib` • `OpenCV / PIL`
