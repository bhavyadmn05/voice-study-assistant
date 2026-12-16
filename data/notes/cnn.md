# Convolutional Neural Networks (Lab Notes)

A convolutional neural network, or CNN, is designed for images and other grid-like data. Instead of connecting every pixel to every neuron, a convolution layer slides a small filter, for example 3 by 3, across the image and computes a dot product at each position. The same filter weights are reused everywhere, which is called parameter sharing. This greatly reduces the number of parameters and lets the network detect a pattern, such as an edge, wherever it appears.

Stride is the number of pixels the filter moves each step, and padding adds a border of zeros so the output keeps its size. Early layers learn simple features such as edges and colours, while deeper layers combine them into shapes and objects.

Pooling layers reduce the spatial size of the feature maps. Max pooling keeps the largest value in each small window, usually 2 by 2, which makes the representation smaller and slightly more robust to small shifts in the image.

ResNet introduced skip connections that add a layer's input to its output. These residual connections make very deep networks easier to train. CNNs are used for image classification, object detection and medical image analysis.
