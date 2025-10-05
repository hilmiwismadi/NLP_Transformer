import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from components.embedding import TokenEmbedding
from components.positional_encoding import PositionalEncoding
from components.multi_head_attention import MultiHeadAttention
from components.feedforward import FeedForward
from components.layer_norm import LayerNorm, ResidualConnection
from components.masking import create_causal_mask
from components.output_layer import OutputLayer

# single decoder block
# architecture: LayerNorm -> MHA -> Residual -> LayerNorm -> FFN -> Residual
class TransformerDecoderBlock:
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout_rate=0.1, seed=42):
        self.embed_dim = embed_dim

        # self-attention part
        self.layer_norm1 = LayerNorm(embed_dim, seed=seed)
        self.multi_head_attn = MultiHeadAttention(embed_dim, num_heads, dropout_rate, seed)
        self.residual1 = ResidualConnection(embed_dim, dropout_rate)

        # feedforward part
        self.layer_norm2 = LayerNorm(embed_dim, seed=seed)
        self.feedforward = FeedForward(embed_dim, ff_hidden_dim, dropout_rate, seed)
        self.residual2 = ResidualConnection(embed_dim, dropout_rate)

    def forward(self, x, mask=None):
        # pre-norm architecture (normalize before sublayer)
        # self attention block
        norm_x = self.layer_norm1(x)
        attn_output, _ = self.multi_head_attn(norm_x, norm_x, norm_x, mask)
        x = self.residual1(x, attn_output)

        # feedforward block
        norm_x = self.layer_norm2(x)
        ff_output = self.feedforward(norm_x)
        x = self.residual2(x, ff_output)

        return x

# main transformer decoder
class TransformerDecoder:
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, ff_hidden_dim,
                 max_seq_len=512, dropout_rate=0.1, seed=42):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # embedding layers
        self.token_embedding = TokenEmbedding(vocab_size, embed_dim, seed)
        self.positional_encoding = PositionalEncoding(max_seq_len, embed_dim)

        # stack decoder blocks
        self.decoder_blocks = []
        for i in range(num_layers):
            block = TransformerDecoderBlock(embed_dim, num_heads, ff_hidden_dim,
                                          dropout_rate, seed + i)
            self.decoder_blocks.append(block)

        # final layer norm sama output projection
        self.layer_norm_final = LayerNorm(embed_dim, seed=seed)
        self.output_layer = OutputLayer(embed_dim, vocab_size, seed)

    def forward(self, token_ids):
        batch_size, seq_len = token_ids.shape

        # embed tokens
        x = self.token_embedding(token_ids)
        # add positional info
        x = self.positional_encoding(x)

        # bikin causal mask biar ga bisa lihat future tokens
        causal_mask = create_causal_mask(batch_size, seq_len)

        # pass through decoder blocks
        for decoder_block in self.decoder_blocks:
            x = decoder_block.forward(x, causal_mask)

        # final normalization
        x = self.layer_norm_final(x)

        # project ke vocab
        logits = self.output_layer(x)

        return logits

    def get_next_token_probabilities(self, token_ids):
        # generate probabilities buat next token
        logits = self.forward(token_ids)
        # ambil logits dari token terakhir
        last_token_logits = logits[:, -1, :]
        # convert ke probabilities
        probabilities = self.output_layer.get_probabilities(last_token_logits)
        return probabilities

    def __call__(self, token_ids):
        return self.forward(token_ids)