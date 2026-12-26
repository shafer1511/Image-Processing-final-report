"""Inference-only Uformer for Flare7K++ (https://github.com/ykdai/Flare7K).
Adapted from basicsr/archs/uformer_arch.py with native PyTorch and bounded window batches.

S-Lab License 1.0

Copyright 2022 S-Lab

Redistribution and use for non-commercial purpose in source and
binary forms, with or without modification, are permitted provided
that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

In the event that redistribution and/or use for commercial purpose in
source or binary forms, with or without modification is required,
please contact the contributor(s) of the work.
"""
import torch
from torch import nn


def _windows(x):
    b, h, w, c = x.shape
    return x.reshape(b, h // 8, 8, w // 8, 8, c).transpose(2, 3).reshape(-1, 64, c)


class _Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.heads = dim // 32
        self.relative_position_bias_table = nn.Parameter(torch.zeros(225, self.heads))
        self.register_buffer("relative_position_index", torch.zeros(64, 64, dtype=torch.long))
        self.qkv = nn.Module()
        self.qkv.to_q = nn.Linear(dim, dim)
        self.qkv.to_kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask):
        bias = self.relative_position_bias_table[self.relative_position_index].permute(2, 0, 1)
        parts = []
        for start in range(0, len(x), 128):
            part = x[start:start + 128]
            q = self.qkv.to_q(part).view(-1, 64, self.heads, 32).transpose(1, 2)
            k, v = self.qkv.to_kv(part).view(-1, 64, 2, self.heads, 32).permute(2, 0, 3, 1, 4)
            score = ((q * (32 ** -.5)) @ k.transpose(-2, -1)) + bias
            if mask is not None:
                score += mask[start:start + len(part), None]
            parts.append((score.softmax(-1) @ v).transpose(1, 2).reshape_as(part))
        return self.proj(torch.cat(parts))


class _Block(nn.Module):
    def __init__(self, dim, shift):
        super().__init__()
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential()
        self.mlp.add_module("fc1", nn.Linear(dim, dim * 4))
        self.mlp.add_module("act", nn.GELU())
        self.mlp.add_module("fc2", nn.Linear(dim * 4, dim))

    def forward(self, x):
        b, h, w, c = x.shape
        v = self.norm1(x)
        mask = None
        if self.shift:
            v = v.roll((-4, -4), (1, 2))
            # Block connections crossing opposite image edges after the cyclic shift.
            labels = x.new_zeros((b, h, w, 1))
            labels[:, -4:] += 1
            labels[:, :, -4:] += 2
            ids = _windows(labels)
            mask = (ids != ids.transpose(1, 2)).to(x.dtype) * -100
        v = self.attn(_windows(v), mask)
        v = v.reshape(b, h // 8, w // 8, 8, 8, c).transpose(2, 3).reshape_as(x)
        x = x + (v.roll((4, 4), (1, 2)) if self.shift else v)
        # Split the wide feed-forward intermediate for laptop memory limits.
        out = torch.empty_like(x)
        for i in range(0, h, 32):
            strip = x[:, i:i+32]
            out[:, i:i+32] = strip + self.mlp(self.norm2(strip))
        return out


def _stage(dim):
    stage = nn.Module()
    stage.blocks = nn.Sequential(_Block(dim, False), _Block(dim, True))
    return stage


def _conv(name, layer):
    module = nn.Module()
    module.add_module(name, nn.Sequential(layer))
    return module


class FlareUformer(nn.Module):
    """Checkpoint-compatible 4-level Uformer. RGB input, clean RGB and flare RGB output."""
    def __init__(self):
        super().__init__()
        self.input_proj = _conv("proj", nn.Conv2d(3, 32, 3, padding=1))
        self.output_proj = _conv("proj", nn.Conv2d(64, 6, 3, padding=1))
        for i, channels in enumerate((32, 64, 128, 256)):
            setattr(self, f"encoderlayer_{i}", _stage(channels))
            # Preserve the upstream spelling for strict state-dict loading.
            down = nn.Conv2d(channels, 2 * channels, 4, 2, 1)
            setattr(self, f"dowsample_{i}", _conv("conv", down))
        self.conv = _stage(512)
        for i, channels in enumerate((256, 128, 64, 32)):
            up = nn.ConvTranspose2d(min(512, 4 * channels), channels, 2, 2)
            setattr(self, f"upsample_{i}", _conv("deconv", up))
            setattr(self, f"decoderlayer_{i}", _stage(2 * channels))

    def forward(self, image):
        x = nn.functional.leaky_relu(self.input_proj.proj(image))
        skips = []
        for i in range(4):
            y = getattr(self, f"encoderlayer_{i}").blocks(x.movedim(1, -1))
            skips.append(y)
            x = getattr(self, f"dowsample_{i}").conv(y.movedim(-1, 1))
        x = self.conv.blocks(x.movedim(1, -1))
        for i in range(4):
            y = getattr(self, f"upsample_{i}").deconv(x.movedim(-1, 1))
            x = getattr(self, f"decoderlayer_{i}").blocks(torch.cat((y.movedim(1, -1), skips.pop()), -1))
        return self.output_proj.proj(x.movedim(-1, 1)).sigmoid()
