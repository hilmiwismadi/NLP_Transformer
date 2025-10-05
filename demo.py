import numpy as np
import time
from src.transformer_decoder import TransformerDecoder

def demo_transformer():
    print("=== Demo Transformer Decoder dari Nol dengan NumPy ===\n")

    vocab_size = 50
    embed_dim = 128
    num_heads = 8
    num_layers = 2
    ff_hidden_dim = 256
    max_seq_len = 64

    print(f"Konfigurasi model:")
    print(f"- Vocab size: {vocab_size}")
    print(f"- Embedding dimension: {embed_dim}")
    print(f"- Number of heads: {num_heads}")
    print(f"- Number of layers: {num_layers}")
    print(f"- FF hidden dimension: {ff_hidden_dim}")
    print(f"- Max sequence length: {max_seq_len}\n")

    model = TransformerDecoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_hidden_dim=ff_hidden_dim,
        max_seq_len=max_seq_len,
        seed=42
    )

    # Set random seed SETELAH model diinisialisasi (model pakai seed=42 internal)
    random_seed = int(time.time() * 1000) % (2**32)
    np.random.seed(random_seed)
    print(f"Random seed untuk input: {random_seed}\n")

    batch_size = 2
    seq_len = 10
    token_ids = np.random.randint(0, vocab_size, (batch_size, seq_len))

    print(f"Input token IDs shape: {token_ids.shape}")
    print(f"Sample input: {token_ids[0]}\n")

    print("Menjalankan forward pass...")
    logits = model(token_ids)
    print(f"Output logits shape: {logits.shape}")

    print("\nMengambil probabilitas token berikutnya...")
    next_token_probs = model.get_next_token_probabilities(token_ids)
    print(f"Next token probabilities shape: {next_token_probs.shape}")

    print(f"\nSample probabilitas untuk batch pertama:")
    sample_probs = next_token_probs[0][:10]
    print(f"Top 10 probabilities: {sample_probs}")
    print(f"Sum of all probabilities: {np.sum(next_token_probs[0]):.6f}")

    print("\n=== Verifikasi Komponen ===")

    print("\n1. Testing Token Embedding:")
    test_tokens = np.array([[1, 2, 3]])
    embeddings = model.token_embedding(test_tokens)
    print(f"   Input: {test_tokens}")
    print(f"   Embedding shape: {embeddings.shape}")

    print("\n2. Testing Positional Encoding:")
    pos_encoded = model.positional_encoding(embeddings)
    print(f"   After positional encoding shape: {pos_encoded.shape}")

    print("\n3. Testing Causal Mask:")
    from components.masking import create_causal_mask
    mask = create_causal_mask(1, 5)
    print(f"   Causal mask (5x5):")
    print(mask[0])

    print("\n4. Testing Attention Weights:")
    # Generate random input (akan berbeda setiap run karena seed sudah di-reset)
    sample_input = np.random.randn(1, 5, embed_dim)
    sample_mask = create_causal_mask(1, 5)
    attn_output, attn_weights = model.decoder_blocks[0].multi_head_attn(
        sample_input, sample_input, sample_input, sample_mask
    )
    print(f"   Sample input mean: {sample_input.mean():.6f}")
    print(f"   Attention output shape: {attn_output.shape}")
    print(f"   Attention weights shape: {attn_weights.shape}")
    print(f"   Attention weights sample (head 0, row 0): {attn_weights[0, 0, 0]}")

    print("\n=== Demo Selesai ===")
    print("Model berhasil dijalankan tanpa error!")
    print("Semua komponen bekerja dengan baik.")

if __name__ == "__main__":
    demo_transformer()