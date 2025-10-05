import numpy as np

# positional encoding buat kasih tau posisi token di sequence
class PositionalEncoding:
    def __init__(self, max_seq_len, embed_dim):
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        # generate encodingnya langsung pas init
        self.encoding = self._generate_encoding()

    def _generate_encoding(self):
        # buat array posisi [0,1,2,...,max_seq_len-1]
        position = np.arange(self.max_seq_len)[:, np.newaxis]

        # hitung div_term buat sinusoidal formula
        # rumusnya dari paper attention is all you need
        div_term = np.exp(np.arange(0, self.embed_dim, 2) * -(np.log(10000.0) / self.embed_dim))

        pe = np.zeros((self.max_seq_len, self.embed_dim))
        # even indices pake sin
        pe[:, 0::2] = np.sin(position * div_term)
        # odd indices pake cos
        pe[:, 1::2] = np.cos(position * div_term)

        return pe

    def forward(self, x):
        seq_len = x.shape[1]
        # tambahin positional encoding ke embedding
        output = x + self.encoding[:seq_len, :]
        return output

    def __call__(self, x):
        return self.forward(x)