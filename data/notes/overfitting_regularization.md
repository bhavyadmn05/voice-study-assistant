# Overfitting and Regularisation (Lab Notes)

Overfitting happens when a model memorises the training data and performs poorly on new data. The warning sign is a training loss that keeps falling while the validation loss starts to rise.

The lab recommends splitting data into 80 percent training, 10 percent validation and 10 percent test sets. The validation set is used to tune hyperparameters and the test set is used only once at the end. Never evaluate only on examples the model was trained on.

Common remedies are as follows. Dropout randomly switches off a fraction of neurons during training, and a typical rate is 0.5 for fully connected layers. L2 regularisation, also called weight decay, adds a penalty on large weights to the loss. Early stopping halts training when the validation loss stops improving. Data augmentation creates extra training examples by flipping, cropping or rotating images. Batch normalisation normalises the activations of each layer, which stabilises and speeds up training and has a mild regularising effect.

Underfitting is the opposite problem, where the model is too simple to capture the pattern, so both training and validation loss stay high.
