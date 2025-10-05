import numpy as np

# layer normalization buat stabilize training
class LayerNorm:
    def __init__(self, embed_dim, eps=1e-6, seed=42):
        np.random.seed(seed)
        self.embed_dim = embed_dim
        self.eps = eps  # small value biar ga divide by zero
        # learnable parameters
        self.gamma = np.ones(embed_dim)
        self.beta = np.zeros(embed_dim)

    def forward(self, x):
        # hitung mean sama variance di dimensi terakhir
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)

        # normalize
        normalized = (x - mean) / np.sqrt(var + self.eps)

        # scale and shift
        output = self.gamma * normalized + self.beta
        return output

    def __call__(self, x):
        return self.forward(x)

# residual connection (add & norm)
class ResidualConnection:
    def __init__(self, embed_dim, dropout_rate=0.1):
        self.layer_norm = LayerNorm(embed_dim)
        self.dropout_rate = dropout_rate

    def forward(self, x, sublayer_output):
        # simple residual: x + F(x)
        return x + sublayer_output

    def __call__(self, x, sublayer_output):
        return self.forward(x, sublayer_output)