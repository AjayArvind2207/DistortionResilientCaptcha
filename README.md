# Distortion-Resilient CAPTCHA Recognition

A hybrid OpenCV + PyTorch pipeline for reading variable-length CAPTCHAs containing digits and lowercase letters. The notebook cleans each image, segments it into characters, classifies each crop, and reconstructs the original CAPTCHA string.

## Techniques used

- **Artifact removal:** detects near-black strike-line pixels and restores them via inpainting.
- **Adaptive binarization:** uses Gaussian adaptive thresholding to handle uneven backgrounds and contrast.
- **Robust character segmentation:** tries connected components first, then smoothed vertical projection, with equal-width slicing as a fallback.
- **Shape-preserving preprocessing:** resizes each crop while maintaining aspect ratio, pads it to a square, and normalizes grayscale values.
- **Character-level CNN:** three convolution blocks with ReLU, batch normalization, pooling, adaptive average pooling, and dropout classify 36 alphanumeric classes.

CLAHE contrast enhancement, bilateral denoising, morphological cleanup, and stronger data augmentation were also explored. However, the simpler preprocessing path performed better in the final run.

## Results

On the included validation run:

- **Character accuracy:** 65.1%
- **Exact CAPTCHA accuracy:** 41.65%
- **Data:** 48,007 training characters and 12,010 validation characters across 36 classes
