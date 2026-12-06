# Part 4 — CNN: my notes

1. Shape of a colour image, and what each axis means.
2. Convolution in one sentence. Output-size formula with stride and padding.
3. What each hand-made filter did (identity, blur, gaussian, sharpen, edges).
4. Step 20: how did gradient descent find the edge kernel? Why is that the core idea of a CNN?
5. Parameter counts: why is a conv layer so much smaller than a Dense layer on the same image?
6. Fashion-MNIST CNN: test accuracy, the epoch where it started overfitting, the most confused pair.
7. Improved CNN: which of augmentation / batch norm / dropout / LR schedule helped most?
8. What did the first-layer filters and feature maps look like vs the deeper ones?
9. Memory (step 21): why does one 5x5 conv layer with 15,200 parameters need 11.4 MB per image?
   Why does training need much more memory than inference?
10. Architectures (step 28): what did LeNet-5, AlexNet, GoogLeNet and ResNet each add?
    Draw a residual block. When does the shortcut need a 1x1 conv?
11. Inception (step 28): how do 1x1 bottlenecks cut the parameters of the 3x3 and 5x5 branches?
12. Other convolutions (step 30): what is Conv1D good for? How does Conv2DTranspose enlarge a map?
    How do SSD/YOLO predict bounding boxes in one pass?
