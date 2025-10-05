# Implementasi Transformer Decoder dari Nol dengan NumPy

Implementasi lengkap arsitektur Transformer decoder-only (GPT-style) menggunakan hanya NumPy, tanpa bantuan library deep learning seperti PyTorch atau TensorFlow.

## Struktur Proyek

```
transformer-nlp/
├── components/           # Komponen-komponen Transformer
│   ├── embedding.py      # Token embedding
│   ├── positional_encoding.py  # Positional encoding sinusoidal
│   ├── attention.py      # Scaled dot-product attention
│   ├── multi_head_attention.py  # Multi-head attention
│   ├── feedforward.py    # Feed-forward network
│   ├── layer_norm.py     # Layer normalization & residual connection
│   ├── masking.py        # Causal masking
│   └── output_layer.py   # Output projection dan softmax
├── src/
│   └── transformer_decoder.py  # Kelas utama TransformerDecoder
├── demo.py               # Script demonstrasi
├── penjelasan_komponen.txt  # Penjelasan detail setiap komponen
└── README.md
```

## Dependencies

Hanya membutuhkan NumPy:
```
numpy>=1.21.0
```

## Cara Menjalankan

1. **Jalankan demo lengkap:**
```bash
python demo.py
```

2. **Test komponen individual:**
```python
import numpy as np
from components.embedding import TokenEmbedding

# Test token embedding
embedding = TokenEmbedding(vocab_size=100, embed_dim=64)
tokens = np.array([[1, 2, 3, 4, 5]])
result = embedding(tokens)
print(f"Shape: {result.shape}")  # [1, 5, 64]
```

3. **Penggunaan model lengkap:**
```python
from src.transformer_decoder import TransformerDecoder

# Inisialisasi model
model = TransformerDecoder(
    vocab_size=50,
    embed_dim=128,
    num_heads=8,
    num_layers=2,
    ff_hidden_dim=256,
    max_seq_len=64
)

# Forward pass
token_ids = np.random.randint(0, 50, (2, 10))  # [batch_size, seq_len]
logits = model(token_ids)  # [batch_size, seq_len, vocab_size]

# Prediksi token berikutnya
next_token_probs = model.get_next_token_probabilities(token_ids)
print(f"Next token probabilities shape: {next_token_probs.shape}")
```

## Komponen yang Diimplementasikan

✅ **Token Embedding** - Lookup table untuk mengubah token ID menjadi vektor dense
✅ **Positional Encoding** - Sinusoidal encoding untuk informasi posisi
✅ **Scaled Dot-Product Attention** - Mekanisme attention dengan softmax
✅ **Multi-Head Attention** - Q, K, V projections, concatenation, dan output projection
✅ **Feed-Forward Network** - 2 lapisan linear dengan aktivasi GELU
✅ **Residual Connection** - Skip connections untuk gradient flow
✅ **Layer Normalization** - Pre-norm architecture untuk stabilitas
✅ **Causal Masking** - Mencegah akses informasi masa depan
✅ **Output Layer** - Proyeksi ke vocab size dan distribusi softmax

## Verifikasi Kebenaran

Model dapat diverifikasi dengan cara:

1. **Cek dimensi tensor:**
   - Input: `[batch_size, seq_len]`
   - Output: `[batch_size, seq_len, vocab_size]`
   - Next token probs: `[batch_size, vocab_size]`

2. **Verifikasi causal mask:**
   - Attention weights harus 0 untuk posisi masa depan
   - Mask berbentuk lower triangular matrix

3. **Verifikasi probabilitas:**
   - Sum probabilitas = 1.0
   - Semua nilai antara 0 dan 1

4. **Test reproducibility:**
   - Hasil konsisten dengan seed yang sama

## Penjelasan Detail

Lihat file `penjelasan_komponen.txt` untuk penjelasan mendalam setiap komponen dalam bahasa Indonesia yang mudah dipahami.

## Fitur Tambahan

- **Modular design:** Setiap komponen dalam file terpisah
- **Clean code:** Implementasi yang mudah dibaca dan dipahami
- **Comprehensive testing:** Demo script dengan verifikasi lengkap
- **Documentation:** Penjelasan detail dalam bahasa Indonesia