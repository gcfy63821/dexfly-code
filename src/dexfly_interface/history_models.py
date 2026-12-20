"""History-only Transformer action policy for paired right/left DAgger."""
import torch
from torch import nn


class HistoryTransformer(nn.Module):
    def __init__(self, history_length=8, width=128, layers=3, heads=4, causal=False):
        super().__init__()
        self.history_length=history_length; self.causal=causal
        self.input=nn.Linear(129,width)
        self.position=nn.Parameter(torch.randn(1,history_length,width)*.02)
        layer=nn.TransformerEncoderLayer(width,heads,width*2,dropout=0.,
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        # Encoder copies must not begin with identical weights.
        for block in self.encoder.layers:
            for p in block.parameters():
                if p.ndim>1:nn.init.xavier_uniform_(p)
        self.norm=nn.LayerNorm(width)
        self.head=nn.Sequential(nn.Linear(width,22),nn.Tanh())
        self.register_buffer('mask',torch.ones(history_length,history_length,dtype=torch.bool).triu(1),persistent=False)

    def encode(self,history):
        if history.shape[-2:]!=(self.history_length,129):raise ValueError('Expected history of 129D hand feedback/context')
        x=self.input(history)+self.position
        return self.norm(self.encoder(x,mask=self.mask if self.causal else None))

    def forward(self,history):return self.head(self.encode(history)[:,-1])

    def supervised_loss(self,history,target):
        return (self(history)-target).square().mean()


def build_model(metadata):
    name = metadata["architecture"]
    if name != "transformer":
        raise ValueError(f"Unsupported architecture: {name}")
    return HistoryTransformer(**metadata["architecture_config"])
