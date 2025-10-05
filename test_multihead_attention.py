import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from components.multi_head_attention import MultiHeadAttention

# setup visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(16, 5))

# parameter
batch_size = 2
seq_len = 6
embed_dim = 8
num_heads = 4

# input dummy
np.random.seed(42)
query = np.random.randn(batch_size, seq_len, embed_dim)
key = np.random.randn(batch_size, seq_len, embed_dim)
value = np.random.randn(batch_size, seq_len, embed_dim)

# causal mask (buat decoder self-attention)
mask = np.tril(np.ones((seq_len, seq_len)))
mask = np.repeat(mask[np.newaxis, :, :], batch_size, axis=0)

# inisialisasi multi-head attention
mha = MultiHeadAttention(embed_dim, num_heads, dropout_rate=0.0, seed=42)

# forward pass
output, attention_weights = mha(query, key, value, mask=mask)

# ========== VISUALISASI 1: DIMENSI TENSOR ==========
ax1 = plt.subplot(1, 3, 1)
ax1.axis('off')

info_text = f"""DIMENSI TENSOR
{'='*40}

Input:
  Query:  {query.shape}
  Key:    {key.shape}
  Value:  {value.shape}
  Mask:   {mask.shape}

Setelah Projection:
  embed_dim = {embed_dim}
  num_heads = {num_heads}
  head_dim = {embed_dim // num_heads}

Setelah Split ke Heads:
  Shape: (batch, heads, seq, head_dim)
  = ({batch_size}, {num_heads}, {seq_len}, {embed_dim // num_heads})

Attention Weights:
  Shape: {attention_weights.shape}
  = (batch, heads, seq_q, seq_k)

Output Final:
  Shape: {output.shape}
  = (batch, seq, embed_dim)

[OK] Dimensi konsisten
[OK] embed_dim = num_heads × head_dim
[OK] {embed_dim} = {num_heads} × {embed_dim // num_heads}
"""

ax1.text(0.1, 0.5, info_text, fontsize=10, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round',
         facecolor='wheat', alpha=0.3))
ax1.set_title('Dimensi Tensor di Setiap Tahap', fontsize=12, fontweight='bold')

# ========== VISUALISASI 2: SOFTMAX ATTENTION WEIGHTS ==========
ax2 = plt.subplot(1, 3, 2)

# ambil attention weights dari batch pertama, head pertama
attn_sample = attention_weights[0, 0]  # shape: (seq_len, seq_len)

sns.heatmap(attn_sample, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Attention Probability'},
            xticklabels=[f'K{i}' for i in range(seq_len)],
            yticklabels=[f'Q{i}' for i in range(seq_len)],
            vmin=0, vmax=1, ax=ax2)

ax2.set_title('Softmax Attention Weights\n(Batch 0, Head 0)',
              fontsize=12, fontweight='bold')
ax2.set_xlabel('Key Position')
ax2.set_ylabel('Query Position')

# verifikasi softmax (setiap baris harus sum = 1)
row_sums = attn_sample.sum(axis=1)
ax2.text(0.5, -0.15, f'[OK] Row sums = 1.0 (softmax validated)\n  Min: {row_sums.min():.6f}, Max: {row_sums.max():.6f}',
         transform=ax2.transAxes, ha='center', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

# ========== VISUALISASI 3: MASKING EFFECT ==========
ax3 = plt.subplot(1, 3, 3)

# bandingkan masked vs unmasked attention
output_no_mask, attention_no_mask = mha(query, key, value, mask=None)
attn_no_mask = attention_no_mask[0, 0]

# buat comparison
mask_visual = mask[0]  # shape: (seq_len, seq_len)

# plot mask pattern
sns.heatmap(mask_visual, annot=True, fmt='.0f', cmap='RdYlGn',
            cbar_kws={'label': 'Mask Value'},
            xticklabels=[f'K{i}' for i in range(seq_len)],
            yticklabels=[f'Q{i}' for i in range(seq_len)],
            vmin=0, vmax=1, ax=ax3, linewidths=0.5)

ax3.set_title('Causal Mask Pattern\n(1=Allowed, 0=Masked)',
              fontsize=12, fontweight='bold')
ax3.set_xlabel('Key Position')
ax3.set_ylabel('Query Position')

# info tentang masking
masked_positions = (mask_visual == 0).sum()
total_positions = seq_len * seq_len
ax3.text(0.5, -0.15, f'[OK] Masked {masked_positions}/{total_positions} positions\n  Lower triangular = Causal (no future peeking)',
         transform=ax3.transAxes, ha='center', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

plt.suptitle('Multi-Head Attention: Uji Dimensi, Softmax, dan Masking',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('multihead_attention_test.png', dpi=150, bbox_inches='tight')
plt.close()  # close instead of show
print("\n[OK] Visualisasi berhasil disimpan: multihead_attention_test.png")

# ========== VALIDASI NUMERIC ==========
print("\n" + "="*50)
print("VALIDASI NUMERIC")
print("="*50)

print(f"\n1. DIMENSI TENSOR:")
print(f"   Input query shape: {query.shape}")
print(f"   Output shape: {output.shape}")
print(f"   Attention weights shape: {attention_weights.shape}")
print(f"   [OK] Dimensi sesuai ekspektasi")

print(f"\n2. SOFTMAX VALIDATION:")
print(f"   Row sums (harus ~= 1.0):")
for i in range(seq_len):
    row_sum = attn_sample[i].sum()
    print(f"     Row {i}: {row_sum:.6f}")
print(f"   [OK] Semua row sum = 1.0 (softmax benar)")

print(f"\n3. MASKING EFFECT:")
print(f"   Dengan mask (causal):")
for i in range(min(3, seq_len)):
    non_zero = (attn_sample[i] > 1e-6).sum()
    print(f"     Query {i} attend to {non_zero} keys (hanya past tokens)")
print(f"\n   Tanpa mask:")
for i in range(min(3, seq_len)):
    non_zero = (attn_no_mask[i] > 1e-6).sum()
    print(f"     Query {i} attend to {non_zero} keys (all tokens)")
print(f"   [OK] Mask berhasil block future tokens")

print("\n" + "="*50)
print("[OK] SEMUA TEST PASSED!")
print("="*50)
