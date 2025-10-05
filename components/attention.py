import numpy as np

# implementasi softmax function
def softmax(x, axis=-1):
    # shift dulu biar numerically stable
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    softmax_result = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    return softmax_result

# scaled dot product attention
class ScaledDotProductAttention:
    def __init__(self, dropout_rate=0.1):
        self.dropout_rate = dropout_rate

    def forward(self, query, key, value, mask=None):
        # ambil dimensi key buat scaling
        d_k = query.shape[-1]

        # hitung attention scores pake dot product
        # transpose key biar dimensinya sesuai
        scores = np.matmul(query, key.transpose(0, 1, 3, 2)) / np.sqrt(d_k)

        # apply mask kalo ada (buat causal attention)
        if mask is not None:
            scores = np.where(mask == 0, -1e9, scores)

        # softmax buat dapetin probability distribution
        attention_weights = softmax(scores, axis=-1)

        # multiply dengan value
        output = np.matmul(attention_weights, value)
        return output, attention_weights

    def __call__(self, query, key, value, mask=None):
        return self.forward(query, key, value, mask)