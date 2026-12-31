# Phase 0: Knowledge Foundations (Task 2 — Smart Meter Reading on the Edge)

## 1. Convolutional Neural Networks (CNNs)

Digital colour images are represented by a 3D array (dimensions $H \times W \times 3$) containing values for the Red, Green and Blue components of each pixel (values usually range from 0–255). However, inputting all pixels into a 'fully-connected' neural network disregards information about their positions and results in excessive numbers of weights. Instead, a CNN applies 'kernels' (or filters — typically $3 \times 3$ in size) to an image. For each position of a kernel on an image, element-wise multiplication of the kernel and a section of the image takes place and these products are summed together to give a single value in a 'feature' map. The 'stride' determines how far (in pixels) a kernel moves at each step (larger strides will result in smaller output maps) whilst 'padding' (usually with zeroes) is applied to maintain the required size of the output map and ensure that pixels at the image boundary are analysed. Subsequent to convolution, a non-linear function (for example ReLU — $\max(0, z)$) is applied to zero out negative values and enable the neural network to recognise more complicated features from data. Earlier layers of a CNN recognise basic local features (for example horizontal/vertical edges and light/dark changes) and later layers combine these feature maps to recognise corners and objects — and ultimately whole digits and/or digital meters. *(Note: Chapter 3 of 3Blue1Brown's 'Deep Learning' video series is entitled 'Backpropagation, intuitively,' and the intuition associated with convolutional neural networks corresponds to that given here for the feature-based approach.)*

## 2. Transfer Learning

YOLO-type deep learning models require thousands of images and considerable GPU resources to train from randomly initialised weights. Transfer learning uses pre-learned weights (from a large dataset such as COCO) to initialise a model — avoiding starting from 'scratch'. Initial model layers recognise features such as edges, patterns and shapes. For a smaller dataset (for example, 60 images from our Smart Meter dataset), we re-train a transfer-learned model (replacing just the last part of the model which performs object detection) to recognise our particular classes. Training time is greatly reduced and overfitting can be avoided.

## 3. INT8 Quantization

Typically, both weights and computations within neural networks are performed using 32-bit floating point numbers (FP32 — 4 bytes per value). With INT8 quantization, FP32 values are converted to 8-bit integers (1 byte per value — values in the range of $[-128, 127]$ or $[0, 255]$) using a linear function with a 'scale' ($S$) and 'zero-point' ($Z$):

$$q = \text{round}\!\left(\frac{r}{S}\right) + Z, \qquad r \approx S(q - Z)$$

Model size can be reduced by ~75% (4× reduction) as weights are quantised from 32- to 8-bits. Integer-based calculations are more efficient and power efficient on edge devices (CPUs/NPUs). However, quantising floating-point values to 256 different levels may cause minor errors. Accuracy (mAP) should therefore be evaluated post-export — assuming no accuracy loss is incorrect. Appropriate $(S, Z)$ ranges for the model are determined using calibration information whilst exporting the model to ensure that activations are not clipped.

## 4. Edge Computing (Lightweight Edge Runtimes)

Full PyTorch/TensorFlow software requires hundreds of megabytes (or even gigabytes) of memory/storage and has significant training requirements — which are not required for model 'inference'. For a Raspberry Pi, a simple interpreter is sufficient to run a pre-compiled `.tflite` graph. LiteRT (`ai_edge_litert` — Google's replacement for `tflite-runtime`) offers a small and quick C++-based Python runtime optimised for running on embedded computer processors and at the edge.
