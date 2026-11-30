from typing import NamedTuple, Tuple

import torch
import torch.nn as nn

from layers.RevIN import RevIN
from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Transformer_EncDec import EncoderLayer, Encoder


class SampleKey(NamedTuple):
    """Identifies a decision row within a frozen DIB generation."""

    asset: str
    dib_config: str
    bar_index: int


class KeyedLogits(NamedTuple):
    """Row keys and task columns for raw logits, in their original order."""

    keys: Tuple[SampleKey, ...]
    tasks: Tuple[str, ...]
    logits: torch.Tensor


class PatchTSTBackbone(nn.Module):
    """Encode one univariate DIB window per row, retaining every patch position."""

    def __init__(self, configs):
        super().__init__()
        if configs.enc_in != 1:
            raise ValueError("enc_in must be 1: each batch row represents one asset window")
        self.seq_len = configs.seq_len
        self.revin_layer = RevIN(num_features=configs.enc_in, affine=configs.affine)
        self.patch_embedding = PatchEmbedding(
            configs.d_model, configs.patch_len, configs.stride, configs.padding, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        patch_num = (configs.seq_len + configs.padding - configs.patch_len) // configs.stride + 1
        self.output_dim = configs.d_model * patch_num
        self.dropout = nn.Dropout(configs.dropout)
        self.attns = None

    def forward(self, windows):
        if windows.ndim != 3 or windows.shape[1:] != (self.seq_len, 1):
            raise ValueError(f"expected [batch, {self.seq_len}, 1], got {tuple(windows.shape)}")
        normalized = self.revin_layer(windows, mode='norm')
        patches, _ = self.patch_embedding(normalized.transpose(1, 2))
        encoded, self.attns = self.encoder(patches)
        return self.dropout(encoded.transpose(1, 2).flatten(start_dim=1))


class _TaskPatchTST(nn.Module):
    """Return [batch, len(tasks)] raw binary logits in the declared task order."""

    def __init__(self, configs):
        super().__init__()
        self.backbone = PatchTSTBackbone(configs)
        self.heads = nn.ModuleDict({
            task: nn.Linear(self.backbone.output_dim, 1) for task in self.tasks
        })

    @property
    def attns(self):
        return self.backbone.attns

    def forward(self, windows):
        representation = self.backbone(windows)
        return torch.cat([self.heads[task](representation) for task in self.tasks], dim=-1)

    def forward_with_keys(self, windows, keys):
        """Carry the caller's sample identities through prediction, outside the encoder."""
        keys = tuple(keys)
        if len(keys) != windows.shape[0]:
            raise ValueError("provide one sample key per input window")
        return KeyedLogits(keys, self.tasks, self(windows))


class SharedDualHeadPatchTST(_TaskPatchTST):
    """Predict Long and Short from one shared backbone."""

    tasks = ("long", "short")


class LongOnlyPatchTST(_TaskPatchTST):
    """Predict Long with a dedicated backbone and head."""

    tasks = ("long",)


class ShortOnlyPatchTST(_TaskPatchTST):
    """Predict Short with a dedicated backbone and head."""

    tasks = ("short",)


Model = SharedDualHeadPatchTST
