import torch
from torch import nn
from transformers import BertConfig, BertModel, GPT2Config, GPT2LMHeadModel, PreTrainedModel

from config import (
    CHORD_CLASSES,
    EOS_TOKEN,
    TIME_SIGNATURE_CLASSES,
    TOKENS_PER_MEASURE,
    TOKENS_PER_SEGMENT,
    ModelConfig,
)

POSITION_CAPACITY = TOKENS_PER_MEASURE + 10


class MeasureEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        size = config.hidden_size
        self.token_embedding = nn.Embedding(EOS_TOKEN + 1, size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, size))
        self.position_embedding = nn.Embedding(TOKENS_PER_SEGMENT + 4, size)
        self.chord_embedding = nn.Embedding(CHORD_CLASSES + 1, size)
        self.time_signature_embedding = nn.Embedding(TIME_SIGNATURE_CLASSES, size)
        self.encoder = BertModel(
            BertConfig(
                hidden_size=size,
                num_hidden_layers=config.encoder_layers,
                num_attention_heads=config.encoder_heads,
                intermediate_size=4 * size,
                max_position_embeddings=POSITION_CAPACITY,
            )
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        cls = self.cls_token.expand(len(tokens), -1, -1)
        inputs = torch.cat((cls, self.token_embedding(tokens)), dim=1)
        positions = torch.arange(inputs.size(1), device=tokens.device)
        inputs = inputs + self.position_embedding(positions)
        return self.encoder(inputs_embeds=inputs).last_hidden_state[:, :1]


class TokenLevelDecoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.base = GPT2LMHeadModel(
            GPT2Config(
                n_embd=config.hidden_size,
                n_layer=config.token_layers,
                n_head=config.token_heads,
                n_positions=POSITION_CAPACITY,
                vocab_size=config.token_vocab_size,
            )
        )
        self.time_signature_embedding = nn.Embedding(TIME_SIGNATURE_CLASSES, config.hidden_size)
        self.chord_embedding = nn.Embedding(CHORD_CLASSES, config.hidden_size)

    def forward(self, summary: torch.Tensor, tokens: torch.Tensor):
        prefix = self.base.transformer.wte(tokens[:, :-1])
        inputs = torch.cat((summary, prefix), dim=1)
        return self.base(inputs_embeds=inputs, labels=tokens, use_cache=False)


class HierarchicalMusicTransformer(PreTrainedModel):
    config_class = ModelConfig

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.measure_encoder = MeasureEncoder(config)
        self.token_decoder = TokenLevelDecoder(config)

    def forward(self, token_indices: torch.Tensor):
        if token_indices.ndim not in (2, 3) or token_indices.size(-1) != TOKENS_PER_SEGMENT:
            raise ValueError("Expected 44 tokens per piano-roll segment.")
        tokens = token_indices.reshape(-1, TOKENS_PER_SEGMENT)
        summary = self.measure_encoder(tokens)
        return self.token_decoder(summary, tokens)
