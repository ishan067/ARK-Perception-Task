# Task 1: ResNet Reading Task

- **Paper**: *Deep Residual Learning for Image Recognition* — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (2015, arXiv:1512.03385).
- **Files**:
  - `resnet_summary.md` — Final ~1-page original summary in plain undergraduate prose.
  - `residual_block_diagram.png` — Clean digital reference diagram comparing Basic (ResNet-18/34) and Bottleneck (ResNet-50/101/152) blocks.
  - `make_diagram.py` — Script that generates `residual_block_diagram.png`.
  - Hand-drawn diagram: `Residual block.pdf` (user-submitted original sketch for the final Overleaf report).

## Key Takeaways for Interview
1. **Degradation vs. Overfitting**: Plain deeper nets show higher *training* error (not just test error).
2. **Residual Formulation**: Learning $f(x)=h(x)-x$ makes identity mapping ($f(x)=0$) much easier to optimize than $h(x)=x$.
3. **Shortcut Dimensions**: Pure identity shortcut adds zero extra parameters; a $1\times1$ projection $W_s x$ is used only when spatial size or channel count changes.
4. **Basic vs. Bottleneck**: Two $3\times3$ convs (ResNet-18/34) vs. $1\times1 \rightarrow 3\times3 \rightarrow 1\times1$ (ResNet-50/101/152) to cut compute.
5. **Additive Gradient Highway**: Because $y = f(x) + x$, backpropagation preserves a direct identity gradient path ($\frac{d}{dx}(x)=1$).
