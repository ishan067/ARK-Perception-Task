# Deep Residual Learning for Image Recognition (He, Zhang, Ren & Sun, 2015)

A neural network is trained to recognise patterns; it is used for image recognition by observing lines, edges, texture, ears, nose, and complex combinations of these. To recognise a complex image, it is intuitive that a deeper network is needed. However, this leads to the **Degradation problem**. It was found that it is more difficult to train deeper layers and that they also performed worse. Thus, the problem was not just overfitting. A deeper neural network should be able to at least reproduce a shallow one by making the extra layers act as identity mappings ($f(x) = x$). However, this was difficult in practice because each layer has to reproduce the input accurately, which becomes increasingly difficult with input complexity.

To overcome this, residual learning (ResNet) was adopted. In this approach, each block is trained to learn the residue ($f(x) = h(x) - x$), so creating an identity mapping only requires training the network for $f(x) = 0$, which is comparatively easier. Here, information passes through two ways:

- **(i) Residual path**: passes through each layer, which learns the residue.
- **(ii) Shortcut path**: a skip connection where the input passes directly.

An element-wise addition is performed at the end. This can only be done if both terms have the same dimensions; if not, the shortcut term is multiplied by a suitable projection $W_s$ (generally a $1\times1$ convolution matrix) to make them compatible. Therefore, $h(x) = f(x) + W_s x$.

The paper introduces two building blocks: a **basic block** and a **bottleneck block**. A basic block has two $3\times3$ convolution layers and is used for networks with fewer layers. A bottleneck block has a $1\times1$ convolution, a $3\times3$ convolution, and a $1\times1$ convolution in that order; it is used for deeper networks because it reduces the computational complexity of the $3\times3$ convolution.

This method also helps in backpropagation. Each layer makes errors while learning its transformation, and those error gradients have to be sent backward. In a very deep plain network, gradients diminish across many layers, so early layers receive very little information. With a skip connection, the gradient can pass directly back (since $\frac{d}{dx}(x) = 1$), creating an **additive gradient highway**.

ResNet achieved considerable improvements, outperforming older networks even with greater depth. It improved pattern recognition in deep networks and made training such networks practical.

Residual connections are everywhere now, in both computer vision and deep learning. Modern object detectors like the YOLO family rely on skip and residual paths.

---

**Hand-drawn diagram**: `Residual block.pdf` (submitted by author).
**Digital reference**: `residual_block_diagram.png` (compares Basic and Bottleneck blocks).
