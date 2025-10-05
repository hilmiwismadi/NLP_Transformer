import numpy as np

# causal mask buat bikin model cuma bisa lihat token sebelumnya
class CausalMask:
    @staticmethod
    def create_mask(seq_len):
        # lower triangular matrix
        # biar token cuma bisa attend ke posisi sebelumnya
        mask = np.tril(np.ones((seq_len, seq_len)))
        return mask

    @staticmethod
    def apply_mask(attention_scores, mask):
        # set -inf buat posisi yang di-mask
        return np.where(mask == 0, -1e9, attention_scores)

# helper function buat bikin causal mask dengan batch
def create_causal_mask(batch_size, seq_len):
    # bikin lower triangular matrix
    mask = np.tril(np.ones((seq_len, seq_len)))

    # add batch dimension
    mask = np.expand_dims(mask, axis=0)

    # duplicate untuk semua batch
    mask = np.repeat(mask, batch_size, axis=0)
    return mask