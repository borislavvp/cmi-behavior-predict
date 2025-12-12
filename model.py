import torch
import torch.nn as nn

class IMUTransformer(nn.Module):
    """
    Minimal Transformer model for gesture classification using IMU only.
    """
    def __init__(self, n_gestures=18, imu_dim=7, hidden_dim=64, n_heads=4, n_layers=2):
        super().__init__()

        self.input_proj = nn.Linear(imu_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.classifier = nn.Linear(hidden_dim, n_gestures)

    def forward(self, imu, seq_len=None):
        """
        imu: [B, T, 7]
        seq_len: [B] lengths BEFORE padding
        """
        x = self.input_proj(imu)  # [B, T, H]

        if seq_len is not None:
            max_len = imu.shape[1]
            mask = torch.arange(max_len, device=imu.device)[None, :] >= seq_len[:, None]
        else:
            mask = None

        x = self.transformer(x, src_key_padding_mask=mask)  # [B, T, H]

        pooled = x.mean(dim=1)  # average pooling

        gesture_logits = self.classifier(pooled)
        return gesture_logits
