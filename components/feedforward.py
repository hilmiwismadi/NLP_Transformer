import numpy as np

# gelu activation function (smoother dari relu)
def gelu(x):
    # approximate gelu pake tanh
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

# feedforward network (2 layer MLP)
class FeedForward:
    def __init__(self, embed_dim, hidden_dim, dropout_rate=0.1, seed=42):
        np.random.seed(seed)
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate

        # layer pertama: embed_dim -> hidden_dim
        self.W1 = np.random.normal(0, 0.02, (embed_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)

        # layer kedua: hidden_dim -> embed_dim
        self.W2 = np.random.normal(0, 0.02, (hidden_dim, embed_dim))
        self.b2 = np.zeros(embed_dim)

    def forward(self, x):
        # first layer + gelu
        hidden = np.dot(x, self.W1) + self.b1
        hidden = gelu(hidden)

        # second layer
        output = np.dot(hidden, self.W2) + self.b2
        return output

    def __call__(self, x):
        return self.forward(x)