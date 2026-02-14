# Face Recognition System with Whitelist-Based Access Control

A real-time biometric authentication system leveraging deep convolutional neural networks for facial feature extraction and cosine similarity-based identity verification against a pre-enrolled whitelist.

![example](example.png)

## System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│  Video Capture  │───▶│  Face Detection  │───▶│  Feature Extraction │
│   (OpenCV)      │    │  (MTCNN/Haar)    │    │    (Facenet512)     │
└─────────────────┘    └──────────────────┘    └──────────┬──────────┘
                                                          │
                                                          ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│  Visualization  │◀───│ Identity Verify  │◀───│  Embedding Space    │
│   (OpenCV)      │    │ (Cosine Distance)│    │   Comparison        │
└─────────────────┘    └──────────────────┘    └─────────────────────┘
```

## Technical Overview

### Deep Metric Learning

This system employs **Facenet512**, a deep residual network trained with triplet loss on large-scale face datasets. The model projects facial images into a 512-dimensional hyperspherical embedding space where Euclidean distances directly correspond to facial similarity.

The triplet loss objective:
```
L(A, P, N) = max(||f(A) - f(P)||² - ||f(A) - f(N)||² + α, 0)
```
Where A=anchor, P=positive, N=negative samples, and α=margin.

### Face Detection Pipeline

The detection backend utilizes a cascaded multi-task framework:

1. **Proposal Network (P-Net)**: Shallow CNN generating candidate bounding boxes via sliding window at multiple scales
2. **Refinement Network (R-Net)**: Filters false positives and refines bbox coordinates via bounding box regression
3. **Output Network (O-Net)**: Final stage producing facial landmarks and confidence scores

Alternatively, Haar cascades provide faster O(n) detection using integral image representations and AdaBoost-trained weak classifiers.

### Feature Extraction

The Facenet512 architecture consists of:
- **Inception-ResNet-v1** backbone with batch normalization
- **Global Average Pooling** layer reducing spatial dimensions
- **L2-normalized** 512-dimensional embedding output

The L2 normalization constrains embeddings to unit hypersphere:
```
e_norm = e / ||e||₂
```

### Identity Verification

Face matching employs **cosine distance** in the embedding space:
```
d_cos(e₁, e₂) = 1 - (e₁ · e₂) / (||e₁|| × ||e₂||)
```

For L2-normalized embeddings, this simplifies to:
```
d_cos = 1 - e₁ · e₂
```

A threshold τ determines verification:
- `d < τ` → **APPROVED** (identity match)
- `d ≥ τ` → **REJECTED** (unknown identity)

Default threshold τ=0.40 optimizes for EER (Equal Error Rate) on standard benchmarks.

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | `Facenet512` | DNN architecture for embedding extraction |
| `DETECTOR_BACKEND` | `opencv` | Face localization algorithm |
| `DISTANCE_THRESHOLD` | `0.40` | Verification decision boundary |
| `CAMERA_INDEX` | `0` | V4L2/DirectShow device ordinal |

### Model Variants

| Model | Embedding Dim | Accuracy (LFW) | Inference Time |
|-------|---------------|----------------|----------------|
| VGG-Face | 2622 | 97.27% | ~150ms |
| Facenet512 | 512 | 99.65% | ~80ms |
| ArcFace | 512 | 99.83% | ~90ms |
| SFace | 128 | 99.60% | ~40ms |

## Execution

```bash
# Environment initialization
uv sync

# Runtime execution
uv run main.py
```

## Hardware Requirements

- **GPU**: CUDA-capable device (compute capability ≥ 7.5 recommended)
- **VRAM**: ≥4GB for Facenet512 inference
- **Camera**: USB/integrated webcam with V4L2/DirectShow support

## Dependencies

- `deepface`: High-level face recognition API wrapping multiple backends
- `tensorflow`: Computational graph execution and GPU acceleration via cuDNN
- `opencv-python`: Real-time video I/O and image processing primitives
- `numpy`: Vectorized numerical operations on n-dimensional arrays
