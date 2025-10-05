import numpy as np

# softmax function
def softmax(x, axis=-1):
    # numerical stability trick
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    result = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    return result

# output layer buat convert hidden states ke vocab probabilities
class OutputLayer:
    def __init__(self, embed_dim, vocab_size, seed=42):
        np.random.seed(seed)
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        # projection matrix ke vocab size
        self.projection = np.random.normal(0, 0.02, (embed_dim, vocab_size))
        self.bias = np.zeros(vocab_size)

    def forward(self, x):
        # linear projection ke vocab space
        logits = np.dot(x, self.projection) + self.bias
        return logits

    def get_probabilities(self, logits):
        # convert logits ke probabilities pake softmax
        probs = softmax(logits, axis=-1)
        return probs

    def __call__(self, x):
        return self.forward(x)