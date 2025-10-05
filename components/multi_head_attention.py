import numpy as np
from .attention import ScaledDotProductAttention

# multi head attention implementation
class MultiHeadAttention:
    def __init__(self, embed_dim, num_heads, dropout_rate=0.1, seed=42):
        np.random.seed(seed)
        # pastiin embed_dim bisa dibagi rata ke semua heads
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # weight matrices buat Q, K, V, sama output projection
        self.W_q = np.random.normal(0, 0.02, (embed_dim, embed_dim))
        self.W_k = np.random.normal(0, 0.02, (embed_dim, embed_dim))
        self.W_v = np.random.normal(0, 0.02, (embed_dim, embed_dim))
        self.W_o = np.random.normal(0, 0.02, (embed_dim, embed_dim))

        # attention mechanism
        self.attention = ScaledDotProductAttention(dropout_rate)

    def forward(self, query, key, value, mask=None):
        batch_size, seq_len, _ = query.shape

        # project input ke Q, K, V
        Q = np.dot(query, self.W_q)
        K = np.dot(key, self.W_k)
        V = np.dot(value, self.W_v)

        # split ke multiple heads
        # reshape + transpose biar formatnya (batch, num_heads, seq_len, head_dim)
        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # handle mask kalo ada
        if mask is not None:
            mask = mask.reshape(batch_size, 1, seq_len, seq_len)
            # duplicate mask buat tiap head
            mask = np.repeat(mask, self.num_heads, axis=1)

        # apply attention
        attention_output, attention_weights = self.attention(Q, K, V, mask)

        # merge balik semua heads
        attention_output = attention_output.transpose(0, 2, 1, 3)
        attention_output = attention_output.reshape(batch_size, seq_len, self.embed_dim)

        # output projection
        output = np.dot(attention_output, self.W_o)
        return output, attention_weights

    def __call__(self, query, key, value, mask=None):
        return self.forward(query, key, value, mask)