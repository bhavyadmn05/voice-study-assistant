# Backpropagation and Optimisation (Lab Notes)

Backpropagation is the algorithm used to train neural networks. After a forward pass computes the prediction and the loss, backpropagation works backwards from the output layer to the input layer and computes the gradient of the loss with respect to every weight. It relies on the chain rule of calculus: the gradient of the loss at an early layer is the product of the local gradients of every layer that lies after it. Each layer therefore receives the gradient from the layer above, multiplies it by its own local derivative and passes the result further back.

Once the gradients are known, an optimiser updates the weights. Plain gradient descent moves each weight a small step against its gradient, and the size of that step is the learning rate. Stochastic gradient descent estimates the gradient from a small mini-batch of examples instead of the whole dataset, which is faster and adds helpful noise. Momentum keeps a running average of past gradients so that updates continue smoothly in a consistent direction.

The lab recommends the Adam optimiser as the default. Adam combines momentum with a separate adaptive step size for every weight, and a good starting learning rate is 0.001. If the loss becomes NaN or jumps around wildly, the learning rate is usually too high. If the loss falls very slowly, it may be too low.

Deep networks can suffer from the vanishing gradient problem: when many small local gradients are multiplied together the gradient shrinks towards zero in the early layers and they stop learning. ReLU activations, careful weight initialisation, batch normalisation and residual connections all help to reduce it.
