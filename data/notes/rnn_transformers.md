# Sequence Models: RNNs, LSTMs and Transformers (Lab Notes)

A recurrent neural network, or RNN, reads a sequence one element at a time and carries a hidden state that summarises what it has seen so far. Plain RNNs struggle with long sequences because gradients vanish when they are propagated back through many time steps.

The LSTM, or long short-term memory network, fixes this with a memory cell controlled by three gates. The forget gate decides what to erase from the cell, the input gate decides what new information to write, and the output gate decides what part of the cell to expose as the hidden state. The GRU is a simpler variant with two gates.

Transformers remove recurrence completely. Self-attention lets every token look at every other token in the sequence and compute a weighted mix of their representations, so the whole sequence is processed in parallel. Multi-head attention runs several attention operations side by side so the model can focus on different relationships at once. Because there is no recurrence, positional encodings are added to tell the model the order of the tokens.

BERT uses the encoder part of the transformer and is good at understanding tasks such as classification. GPT uses the decoder part and generates text one token at a time.
