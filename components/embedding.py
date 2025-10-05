import numpy as np

# class buat embedding token jadi vektor
class TokenEmbedding:
    def __init__(self, vocab_size, embed_dim, seed=42):
        np.random.seed(seed)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        # bikin weight matrix random, pake distribusi normal
        self.weight = np.random.normal(0, 0.02, (vocab_size, embed_dim))

    def forward(self, token_ids):
        # ambil embedding dari weight matrix
        embeddings = self.weight[token_ids]
        return embeddings

    def __call__(self, token_ids):
        return self.forward(token_ids)