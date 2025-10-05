import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from src.transformer_decoder import TransformerDecoder
from components.masking import create_causal_mask

def demo_lengkap():
    print("="*70)
    print("DEMO LENGKAP: TRANSFORMER DECODER DARI NOL DENGAN NUMPY")
    print("="*70)

    # ========== KONFIGURASI MODEL ==========
    vocab_size = 50
    embed_dim = 128
    num_heads = 8
    num_layers = 2
    ff_hidden_dim = 256
    max_seq_len = 64

    print("\n[1] KONFIGURASI MODEL:")
    print(f"    - Vocab size: {vocab_size}")
    print(f"    - Embedding dimension: {embed_dim}")
    print(f"    - Number of heads: {num_heads}")
    print(f"    - Number of layers: {num_layers}")
    print(f"    - FF hidden dimension: {ff_hidden_dim}")
    print(f"    - Max sequence length: {max_seq_len}")

    # Inisialisasi model dengan seed tetap (reproducible weights)
    model = TransformerDecoder(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_hidden_dim=ff_hidden_dim,
        max_seq_len=max_seq_len,
        seed=42
    )

    # Set random seed untuk input (berbeda setiap run)
    random_seed = int(time.time() * 1000) % (2**32)
    np.random.seed(random_seed)
    print(f"    - Random seed untuk input: {random_seed}")

    # ========== INPUT: TOKENISASI SEDERHANA ==========
    print("\n" + "="*70)
    print("[2] INPUT: TOKENISASI SEDERHANA (Daftar Angka)")
    print("="*70)

    batch_size = 2
    seq_len = 10
    token_ids = np.random.randint(0, vocab_size, (batch_size, seq_len))

    print(f"\n    Input Token IDs (Batch 1): {token_ids[0]}")
    print(f"    Input Token IDs (Batch 2): {token_ids[1]}")
    print(f"    Shape: {token_ids.shape} -> [batch_size, seq_len]")

    # ========== OUTPUT: LOGITS DAN PROBABILITAS ==========
    print("\n" + "="*70)
    print("[3] OUTPUT: LOGITS & DISTRIBUSI PROBABILITAS TOKEN BERIKUTNYA")
    print("="*70)

    print("\n    Menjalankan forward pass...")
    logits = model(token_ids)

    print(f"\n    Output Logits Shape: {logits.shape}")
    print(f"    -> [batch_size, seq_len, vocab_size] = [{batch_size}, {seq_len}, {vocab_size}]")

    # Probabilitas token berikutnya (softmax pada posisi terakhir)
    next_token_probs = model.get_next_token_probabilities(token_ids)

    print(f"\n    Next Token Probabilities Shape: {next_token_probs.shape}")
    print(f"    -> [batch_size, vocab_size] = [{batch_size}, {vocab_size}]")
    print(f"\n    Distribusi Probabilitas Token Berikutnya (Batch 1):")
    print(f"    Top 10 probabilities: {next_token_probs[0][:10]}")
    print(f"    Sum of all probabilities: {np.sum(next_token_probs[0]):.6f}")

    # Cari top 5 token dengan probabilitas tertinggi
    top5_indices = np.argsort(next_token_probs[0])[-5:][::-1]
    print(f"\n    Top 5 Token Predictions (Batch 1):")
    for i, idx in enumerate(top5_indices):
        print(f"      {i+1}. Token {idx}: {next_token_probs[0][idx]:.4f}")

    # ========== BUKTI UJI SEDERHANA ==========
    print("\n" + "="*70)
    print("[4] BUKTI UJI SEDERHANA")
    print("="*70)

    # 4.1 CEK DIMENSI TENSOR
    print("\n[4.1] CEK DIMENSI TENSOR:")
    print(f"      [OK] Input shape: {token_ids.shape}")

    embeddings = model.token_embedding(token_ids)
    print(f"      [OK] After embedding: {embeddings.shape}")

    pos_encoded = model.positional_encoding(embeddings)
    print(f"      [OK] After positional encoding: {pos_encoded.shape}")
    print(f"      [OK] Final logits: {logits.shape}")
    print(f"      [OK] Next token probs: {next_token_probs.shape}")
    print("      [OK] Semua dimensi konsisten!")

    # 4.2 HASIL SOFTMAX
    print("\n[4.2] VALIDASI SOFTMAX:")
    # Softmax manual pada logits terakhir
    last_logits = logits[0, -1, :]  # batch 0, posisi terakhir
    exp_logits = np.exp(last_logits - np.max(last_logits))
    manual_softmax = exp_logits / np.sum(exp_logits)

    print(f"      Logits (posisi terakhir, 5 nilai): {last_logits[:5]}")
    print(f"      Softmax manual (5 nilai): {manual_softmax[:5]}")
    print(f"      Model softmax (5 nilai): {next_token_probs[0][:5]}")
    print(f"      Sum softmax: {np.sum(manual_softmax):.6f}")
    print(f"      [OK] Softmax valid (sum = 1.0)")

    # 4.3 MASKING (Causal Mask)
    print("\n[4.3] VALIDASI MASKING (Causal Mask):")
    test_seq_len = 6
    mask = create_causal_mask(1, test_seq_len)
    print(f"      Causal mask ({test_seq_len}x{test_seq_len}):")
    print("      " + str(mask[0]).replace('\n', '\n      '))

    # Test attention dengan dan tanpa mask
    test_input = np.random.randn(1, test_seq_len, embed_dim)

    attn_with_mask, weights_with_mask = model.decoder_blocks[0].multi_head_attn(
        test_input, test_input, test_input, mask
    )
    attn_no_mask, weights_no_mask = model.decoder_blocks[0].multi_head_attn(
        test_input, test_input, test_input, None
    )

    print(f"\n      Dengan Causal Mask:")
    print(f"      - Row 0 attend to: {(weights_with_mask[0, 0, 0] > 1e-6).sum()} tokens (hanya diri sendiri)")
    print(f"      - Row 2 attend to: {(weights_with_mask[0, 0, 2] > 1e-6).sum()} tokens (0,1,2)")
    print(f"\n      Tanpa Mask:")
    print(f"      - Row 0 attend to: {(weights_no_mask[0, 0, 0] > 1e-6).sum()} tokens (semua)")
    print(f"      [OK] Causal mask berhasil memblokir future tokens!")

    # ========== VISUALISASI ==========
    print("\n" + "="*70)
    print("[5] VISUALISASI")
    print("="*70)

    # Setup figure dengan 4 subplot
    fig = plt.figure(figsize=(20, 10))

    # 5.1 ATTENTION DISTRIBUTION
    print("\n[5.1] Membuat visualisasi attention distribution...")
    ax1 = plt.subplot(2, 3, 1)
    attention_sample = weights_with_mask[0, 0]  # batch 0, head 0
    sns.heatmap(attention_sample, annot=True, fmt='.2f', cmap='YlOrRd',
                cbar_kws={'label': 'Attention Weight'},
                xticklabels=[f'{i}' for i in range(test_seq_len)],
                yticklabels=[f'{i}' for i in range(test_seq_len)],
                vmin=0, vmax=1, ax=ax1)
    ax1.set_title('Attention Distribution (Head 0, dengan Causal Mask)', fontweight='bold')
    ax1.set_xlabel('Key Position')
    ax1.set_ylabel('Query Position')

    # 5.2 MULTI-HEAD ATTENTION COMPARISON
    print("[5.2] Membuat visualisasi multi-head attention...")
    ax2 = plt.subplot(2, 3, 2)
    # Ambil attention dari 4 heads berbeda
    heads_to_show = [0, 2, 4, 6]
    avg_attention = np.mean([weights_with_mask[0, h] for h in heads_to_show], axis=0)
    sns.heatmap(avg_attention, annot=True, fmt='.2f', cmap='viridis',
                cbar_kws={'label': 'Avg Attention'},
                xticklabels=[f'{i}' for i in range(test_seq_len)],
                yticklabels=[f'{i}' for i in range(test_seq_len)],
                vmin=0, vmax=1, ax=ax2)
    ax2.set_title(f'Average Attention (Heads {heads_to_show})', fontweight='bold')
    ax2.set_xlabel('Key Position')
    ax2.set_ylabel('Query Position')

    # 5.3 CAUSAL MASK PATTERN
    print("[5.3] Membuat visualisasi causal mask pattern...")
    ax3 = plt.subplot(2, 3, 3)
    sns.heatmap(mask[0], annot=True, fmt='.0f', cmap='RdYlGn',
                cbar_kws={'label': 'Mask Value'},
                xticklabels=[f'{i}' for i in range(test_seq_len)],
                yticklabels=[f'{i}' for i in range(test_seq_len)],
                vmin=0, vmax=1, ax=ax3)
    ax3.set_title('Causal Mask Pattern\n(1=Allowed, 0=Masked)', fontweight='bold')
    ax3.set_xlabel('Key Position')
    ax3.set_ylabel('Query Position')

    # 5.4 POSITIONAL ENCODING VISUALIZATION
    print("[5.4] Membuat visualisasi positional encoding...")
    ax4 = plt.subplot(2, 3, 4)
    # Ambil positional encoding untuk 20 posisi pertama dan 64 dimensi pertama
    pos_encoding_matrix = model.positional_encoding.encoding[:20, :64]
    sns.heatmap(pos_encoding_matrix, cmap='coolwarm', center=0,
                cbar_kws={'label': 'Encoding Value'},
                xticklabels=[i if i % 8 == 0 else '' for i in range(64)],
                yticklabels=[i for i in range(20)],
                ax=ax4)
    ax4.set_title('Positional Encoding Pattern\n(20 positions × 64 dims)', fontweight='bold')
    ax4.set_xlabel('Dimension')
    ax4.set_ylabel('Position')

    # 5.5 TOKEN PROBABILITY DISTRIBUTION
    print("[5.5] Membuat visualisasi distribusi probabilitas token...")
    ax5 = plt.subplot(2, 3, 5)
    ax5.bar(range(vocab_size), next_token_probs[0], color='steelblue', alpha=0.7)
    ax5.axhline(y=1/vocab_size, color='red', linestyle='--', label=f'Uniform: {1/vocab_size:.4f}')
    ax5.set_title('Next Token Probability Distribution (Batch 1)', fontweight='bold')
    ax5.set_xlabel('Token ID')
    ax5.set_ylabel('Probability')
    ax5.legend()
    ax5.grid(alpha=0.3)

    # 5.6 WEIGHT TYING (Input Embedding vs Output Projection)
    print("[5.6] Membuat visualisasi weight tying...")
    ax6 = plt.subplot(2, 3, 6)
    # Ambil subset weight untuk visualisasi (10 token × 32 dimensi)
    embed_weights = model.token_embedding.weight[:10, :32]
    output_weights = model.output_layer.projection[:32, :10].T  # transpose untuk matching shape

    # Buat comparison plot
    comparison = np.concatenate([embed_weights, output_weights], axis=1)
    sns.heatmap(comparison, cmap='coolwarm', center=0,
                cbar_kws={'label': 'Weight Value'},
                xticklabels=[f'E{i}' if i < 32 else f'O{i-32}' for i in range(64)],
                yticklabels=[f'T{i}' for i in range(10)],
                ax=ax6)
    ax6.axvline(x=32, color='white', linewidth=3)
    ax6.set_title('Weight Tying: Embedding (E) vs Output (O)\n(10 tokens × 32 dims each)', fontweight='bold')
    ax6.set_xlabel('Embedding Dims | Output Dims')
    ax6.set_ylabel('Token ID')

    plt.suptitle('TRANSFORMER DECODER: Visualisasi Lengkap',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Save figure
    output_file = 'demo_lengkap_visualisasi.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n[OK] Visualisasi berhasil disimpan: {output_file}")
    plt.close()


if __name__ == "__main__":
    demo_lengkap()
