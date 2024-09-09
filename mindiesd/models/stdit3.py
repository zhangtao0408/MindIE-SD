# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import numpy as np
import torch
import torch.nn as nn

from transformers import PretrainedConfig, PreTrainedModel
from mindiesd.layers.utils import rearrange

from mindiesd.layers.attention import Attention, MultiHeadCrossAttention
from mindiesd.layers.embedding import CaptionEmbedder, PatchEmbed3D, PositionEmbedding2D, SizeEmbedder, \
    TimestepEmbedder, RotaryEmbedding
from mindiesd.layers.activation import approx_gelu
from mindiesd.layers.norm import AdaLayerNorm
from mindiesd.layers.mlp import Mlp
from mindiesd.models.parallel_mgr import get_sequence_parallel_group
from mindiesd.models.comm import (
    all_to_all_with_pad,
    get_spatial_pad,
    get_temporal_pad,
    set_spatial_pad,
    set_temporal_pad,
    split_sequence,
    gather_sequence,
)


class T2IFinalLayer(nn.Module):
    """
    The final layer of PixArt.
    """

    def __init__(self, hidden_size, num_patch, out_channels, d_t=None, d_s=None):
        super().__init__()
        self.norm_final = AdaLayerNorm(hidden_size, eps=1e-6)

        self.linear = nn.Linear(hidden_size, num_patch * out_channels, bias=True)
        self.scale_shift_table = nn.Parameter(torch.randn(2, hidden_size) / hidden_size ** 0.5)
        self.out_channels = out_channels
        self.d_t = d_t
        self.d_s = d_s

    def t_mask_select(self, x_mask, x, masked_x, t, s):
        # x: [B, (T, S), C], mased_x: [B, (T, S), C], x_mask: [B, T]
        x = rearrange(x, "B (T S) C -> B T S C", t=t, s=s)
        masked_x = rearrange(masked_x, "B (T S) C -> B T S C", t=t, s=s)
        x = torch.where(x_mask[:, :, None, None], x, masked_x)
        x = rearrange(x, "B T S C -> B (T S) C")
        return x

    def forward(self, x, t, x_mask=None, t0=None, d_t=None, d_s=None):
        if d_t is None:
            d_t = self.d_t
        if d_s is None:
            d_s = self.d_s
        shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
        x = self.norm_final(x, shift, 1 + scale[0])

        if x_mask is not None:
            shift_zero, scale_zero = (self.scale_shift_table[None] + t0[:, None]).chunk(2, dim=1)
            x_zero = self.norm_final(x, shift_zero, 1 + scale_zero)
            x = self.t_mask_select(x_mask, x, x_zero, d_t, d_s)
        x = self.linear(x)
        return x


class STDiT3Block(nn.Module):
    def __init__(
            self,
            hidden_size,
            num_heads,
            mlp_ratio=4.0,
            drop_path=0.0,
            rope=None,
            qk_norm=False,
            temporal=False,
            enable_flash_attn=False,
            enable_layernorm_kernel=False,
            enable_sequence_parallelism=False,
    ):
        super().__init__()
        self.temporal = temporal
        self.hidden_size = hidden_size
        self.enable_flash_attn = enable_flash_attn
        self.enable_sequence_parallelism = enable_sequence_parallelism

        attn_cls = Attention
        mha_cls = MultiHeadCrossAttention

        self.norm1 = AdaLayerNorm(hidden_size, eps=1e-6)
        self.attn = attn_cls(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=qk_norm,
            rope=rope,
            enable_flash_attn=enable_flash_attn,
        )

        self.cross_attn = mha_cls(hidden_size, num_heads)
        self.norm2 = AdaLayerNorm(hidden_size, eps=1e-6)

        self.mlp = Mlp(
            features_in=hidden_size, features_hidden=int(hidden_size * mlp_ratio), act_layer=approx_gelu)
        self.drop_path = nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size ** 0.5)

    def t_mask_select(self, x_mask, x, masked_x, t, s):
        # x: [B, (T, S), C], mased_x: [B, (T, S), C], x_mask: [B, T]
        x = rearrange(x, "B (T S) C -> B T S C", t=t, s=s)
        masked_x = rearrange(masked_x, "B (T S) C -> B T S C", t=t, s=s)
        x = torch.where(x_mask[:, :, None, None], x, masked_x)
        x = rearrange(x, "B T S C -> B (T S) C")
        return x

    def forward(
            self,
            x,
            y,
            t,
            mask=None,  # text mask
            x_mask=None,  # temporal mask
            t0=None,  # t with timestamp=0
            number_frames=None,  # number of frames
            number_pixel_patches=None,  # number of pixel patches
    ):
        # prepare modulate parameters
        x_shape0_b, x_shape1_n, x_shape2_c = x.shape

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.scale_shift_table[None] + t.reshape(x_shape0_b, 6, -1)
        ).chunk(6, dim=1)
        if x_mask is not None:
            shift_msa_zero, scale_msa_zero, gate_msa_zero, shift_mlp_zero, scale_mlp_zero, gate_mlp_zero = (
                    self.scale_shift_table[None] + t0.reshape(x_shape0_b, 6, -1)
            ).chunk(6, dim=1)

        # modulate: attention
        x_m = self.norm1(x, shift_msa, 1 + scale_msa[0])
        if x_mask is not None:
            x_m_zero = self.norm1(x, shift_msa_zero, scale_msa_zero)
            x_m = self.t_mask_select(x_mask, x_m, x_m_zero, number_frames, number_pixel_patches)

        # modulate: attention
        if self.temporal:
            if self.enable_sequence_parallelism:
                x_m, number_pixel_patches, number_frames = self.dynamic_switch(
                    x_m, number_pixel_patches, number_frames, temporal_to_spatial=True)
            x_m = rearrange(x_m, "B (T S) C -> (B S) T C", t=number_frames, s=number_pixel_patches)
            x_m = self.attn(x_m)
            x_m = rearrange(x_m, "(B S) T C -> B (T S) C", t=number_frames, s=number_pixel_patches)
            if self.enable_sequence_parallelism:
                x_m, number_pixel_patches, number_frames = self.dynamic_switch(
                    x_m, number_pixel_patches, number_frames, temporal_to_spatial=False)

        else:
            x_m = rearrange(x_m, "B (T S) C -> (B T) S C", t=number_frames, s=number_pixel_patches)
            x_m = self.attn(x_m)
            x_m = rearrange(x_m, "(B T) S C -> B (T S) C", t=number_frames, s=number_pixel_patches)

        # modulate: attention
        x_m_s = gate_msa * x_m
        if x_mask is not None:
            x_m_s_zero = gate_msa_zero * x_m
            x_m_s = self.t_mask_select(x_mask, x_m_s, x_m_s_zero, number_frames, number_pixel_patches)

        # residual
        x = x + self.drop_path(x_m_s)

        # cross attention
        x = x + self.cross_attn(x, y, mask)

        # modulate: MLP
        x_m = self.norm2(x, shift_mlp, 1 + scale_mlp[0])
        if x_mask is not None:
            x_m_zero = self.norm2(x, shift_mlp_zero, scale_mlp_zero)
            x_m = self.t_mask_select(x_mask, x_m, x_m_zero, number_frames, number_pixel_patches)

        # MLP
        x_m = self.mlp(x_m)

        # modulate: MLP
        x_m_s = gate_mlp * x_m
        if x_mask is not None:
            x_m_s_zero = gate_mlp_zero * x_m
            x_m_s = self.t_mask_select(x_mask, x_m_s, x_m_s_zero, number_frames, number_pixel_patches)

        # residual
        x = x + self.drop_path(x_m_s)

        return x

    def dynamic_switch(self, x, s, t, temporal_to_spatial: bool):
        if temporal_to_spatial:
            scatter_dim, gather_dim = 2, 1
            scatter_pad = get_spatial_pad()
            gather_pad = get_temporal_pad()
        else:
            scatter_dim, gather_dim = 1, 2
            scatter_pad = get_temporal_pad()
            gather_pad = get_spatial_pad()

        x = rearrange(x, "B (T S) C -> B T S C", t=t, s=s)

        x = all_to_all_with_pad(
            x,
            get_sequence_parallel_group(),
            scatter_dim=scatter_dim,
            gather_dim=gather_dim,
            scatter_pad=scatter_pad,
            gather_pad=gather_pad,
        )

        new_s, new_t = x.shape[2], x.shape[1]

        x = rearrange(x, "B T S C -> B (T S) C", t=new_t, s=new_s)
        return x, new_s, new_t


class STDiT3Config(PretrainedConfig):
    model_type = "STDiT3"

    def __init__(
            self,
            input_size=(None, None, None),
            input_sq_size=512,
            in_channels=4,
            patch_size=(1, 2, 2),
            hidden_size=1152,
            depth=28,
            num_heads=16,
            mlp_ratio=4.0,
            class_dropout_prob=0.1,
            pred_sigma=True,
            drop_path=0.0,
            caption_channels=4096,
            model_max_length=300,
            qk_norm=True,
            enable_flash_attn=False,
            enable_layernorm_kernel=False,
            enable_sequence_parallelism=False,
            only_train_temporal=False,
            freeze_y_embedder=False,
            skip_y_embedder=False,
            use_cache=False,
            cache_interval=2,
            cache_start=3,
            num_cache_layer=13,
            cache_start_steps=5,
            **kwargs,
    ):
        self.input_size = input_size
        self.input_sq_size = input_sq_size
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.class_dropout_prob = class_dropout_prob
        self.pred_sigma = pred_sigma
        self.drop_path = drop_path
        self.caption_channels = caption_channels
        self.model_max_length = model_max_length
        self.qk_norm = qk_norm
        self.enable_flash_attn = enable_flash_attn
        self.enable_layernorm_kernel = enable_layernorm_kernel
        self.enable_sequence_parallelism = enable_sequence_parallelism
        self.only_train_temporal = only_train_temporal
        self.freeze_y_embedder = freeze_y_embedder
        self.skip_y_embedder = skip_y_embedder

        self.use_cache = use_cache
        self.cache_interval = cache_interval
        self.cache_start = cache_start
        self.num_cache_layer = num_cache_layer
        self.cache_start_steps = cache_start_steps

        super().__init__(**kwargs)


class STDiT3(PreTrainedModel):
    config_class = STDiT3Config

    def __init__(self, config):
        super().__init__(config)
        self.pred_sigma = config.pred_sigma
        self.in_channels = config.in_channels
        self.out_channels = config.in_channels * 2 if config.pred_sigma else config.in_channels

        # model size related
        self.depth = config.depth
        self.mlp_ratio = config.mlp_ratio
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads

        # computation related
        self.drop_path = config.drop_path
        self.enable_flash_attn = config.enable_flash_attn
        self.enable_layernorm_kernel = config.enable_layernorm_kernel
        self.enable_sequence_parallelism = config.enable_sequence_parallelism

        # input size related
        self.patch_size = config.patch_size
        self.input_sq_size = config.input_sq_size
        self.pos_embed = PositionEmbedding2D(config.hidden_size)
        self.rope = RotaryEmbedding(dim=self.hidden_size // self.num_heads)

        # embedding
        self.init_embedding(config)

        self.init_blocks(config)

        # final layer
        self.final_layer = T2IFinalLayer(config.hidden_size, np.prod(self.patch_size), self.out_channels)

        self.initialize_weights()
        if config.only_train_temporal:
            for param in self.parameters():
                param.requires_grad = False
            for block in self.temporal_blocks:
                for param in block.parameters():
                    param.requires_grad = True

        if config.freeze_y_embedder:
            for param in self.y_embedder.parameters():
                param.requires_grad = False

        self.init_cache(config)

    def init_embedding(self, config):
        self.x_embedder = PatchEmbed3D(config.patch_size, config.in_channels, config.hidden_size)
        self.t_embedder = TimestepEmbedder(config.hidden_size)
        self.fps_embedder = SizeEmbedder(self.hidden_size)
        self.t_block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True),
        )
        self.y_embedder = CaptionEmbedder(
            in_channels=config.caption_channels,
            hidden_size=config.hidden_size,
            uncond_prob=config.class_dropout_prob,
            act_layer=approx_gelu,
            token_num=config.model_max_length,
        )

    def init_blocks(self, config):
        # spatial blocks
        drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]

        self.spatial_blocks = nn.ModuleList(
            [
                STDiT3Block(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=drop_path[i],
                    qk_norm=config.qk_norm,
                    enable_flash_attn=config.enable_flash_attn,
                    enable_layernorm_kernel=config.enable_layernorm_kernel,
                    enable_sequence_parallelism=config.enable_sequence_parallelism,
                )
                for i in range(config.depth)
            ]
        )

        # temporal blocks
        drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]
        self.temporal_blocks = nn.ModuleList(
            [
                STDiT3Block(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=drop_path[i],
                    qk_norm=config.qk_norm,
                    enable_flash_attn=config.enable_flash_attn,
                    enable_layernorm_kernel=config.enable_layernorm_kernel,
                    enable_sequence_parallelism=config.enable_sequence_parallelism,
                    # temporal
                    temporal=True,
                    rope=self.rope.rotate_queries_or_keys,
                )
                for i in range(config.depth)
            ]
        )

    def init_cache(self, config):
        self.use_cache = config.use_cache
        self.cache_interval = config.cache_interval
        self.cache_start = config.cache_start
        self.num_cache_layer = config.num_cache_layer
        self.cache_start_steps = config.cache_start_steps

        self.delta_cache = None

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize fps_embedder
        nn.init.normal_(self.fps_embedder.mlp[0].weight, std=0.02)
        nn.init.constant_(self.fps_embedder.mlp[0].bias, 0)
        nn.init.constant_(self.fps_embedder.mlp[2].weight, 0)
        nn.init.constant_(self.fps_embedder.mlp[2].bias, 0)

        # Initialize timporal blocks
        for block in self.temporal_blocks:
            nn.init.constant_(block.attn.proj.weight, 0)
            nn.init.constant_(block.cross_attn.proj.weight, 0)
            nn.init.constant_(block.mlp.fc2.weight, 0)

    def get_dynamic_size(self, x):
        _, _, x_shape2_t, x_shape3_h, x_shape4_w = x.size()
        if x_shape2_t % self.patch_size[0] != 0:
            x_shape2_t += self.patch_size[0] - x_shape2_t % self.patch_size[0]
        if x_shape3_h % self.patch_size[1] != 0:
            x_shape3_h += self.patch_size[1] - x_shape3_h % self.patch_size[1]
        if x_shape4_w % self.patch_size[2] != 0:
            x_shape4_w += self.patch_size[2] - x_shape4_w % self.patch_size[2]
        x_shape2_t = x_shape2_t // self.patch_size[0]
        x_shape3_h = x_shape3_h // self.patch_size[1]
        x_shape4_w = x_shape4_w // self.patch_size[2]
        return (x_shape2_t, x_shape3_h, x_shape4_w)

    def encode_text(self, y, mask=None):
        y = self.y_embedder(y, self.training)  # [B, 1, N_token, C]
        if mask is not None:
            if mask.shape[0] != y.shape[0]:
                mask = mask.repeat(y.shape[0] // mask.shape[0], 1)
            mask = mask.squeeze(1).squeeze(1)
            y = y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, self.hidden_size)
            y_lens = mask.sum(dim=1).tolist()
        else:
            y_lens = [y.shape[2]] * y.shape[0]
            y = y.squeeze(1).view(1, -1, self.hidden_size)
        return y, y_lens

    def forward(self, x, timestep, y, mask=None, x_mask=None, fps=None, height=None, width=None, t_idx=0, **kwargs):

        dtype = self.x_embedder.proj.weight.dtype
        x_shape0_b = x.size(0)
        x = x.to(dtype)
        timestep = timestep.to(dtype)
        y = y.to(dtype)

        # === get pos embed ===
        _, _, tx, hx, wx = x.size()
        x_shape0_t, x_shape1_h, x_shape2_w = self.get_dynamic_size(x)
        s_hw = x_shape1_h * x_shape2_w
        base_size = round(s_hw ** 0.5)
        resolution_sq = (height[0].item() * width[0].item()) ** 0.5
        scale = resolution_sq / self.input_sq_size
        pos_emb = self.pos_embed(x, x_shape1_h, x_shape2_w, scale=scale, base_size=base_size)

        # === get timestep embed ===
        t = self.t_embedder(timestep, dtype=x.dtype)  # [B, C]
        fps = self.fps_embedder(fps.unsqueeze(1), x_shape0_b)
        t = t + fps
        t_mlp = self.t_block(t)
        t0 = t0_mlp = None
        if x_mask is not None:
            t0_timestep = torch.zeros_like(timestep)
            t0 = self.t_embedder(t0_timestep, dtype=x.dtype)
            t0 = t0 + fps
            t0_mlp = self.t_block(t0)

        # === get y embed ===
        if self.config.skip_y_embedder:
            y_lens = mask
            if isinstance(y_lens, torch.Tensor):
                y_lens = y_lens.long().tolist()
        else:
            y, y_lens = self.encode_text(y, mask)

        # === get x embed ===
        x = self.x_embedder(x)  # [B, N, C]
        x = rearrange(x, "B (T S) C -> B T S C", t=x_shape0_t, s=s_hw)
        x = x + pos_emb

        # === if dsp parallel, split x across T ===
        if self.enable_sequence_parallelism:
            set_temporal_pad(x_shape0_t)
            set_spatial_pad(s_hw)
            x = split_sequence(
                x, get_sequence_parallel_group(), dim=1, pad=get_temporal_pad()
            )
            x_shape0_t = x.shape[1]
            x_mask_org = x_mask
            if x_mask is not None:
                x_mask = split_sequence(
                    x_mask, get_sequence_parallel_group(), dim=1, pad=get_temporal_pad()
                )

        x = rearrange(x, "B T S C -> B (T S) C", t=x_shape0_t, s=s_hw)

        x = self.forward_blocks(x, y, x_mask, x_shape0_t, s_hw, y_lens, t_mlp, t0_mlp, t_idx)

        # === if dsp parallel, gather x across T ===
        if self.enable_sequence_parallelism:
            x = rearrange(x, "B (T S) C -> B T S C", t=x_shape0_t, s=s_hw)
            x = gather_sequence(
                x, get_sequence_parallel_group(), dim=1, pad=get_temporal_pad()
            )
            x_shape0_t, s_hw = x.shape[1], x.shape[2]
            x = rearrange(x, "B T S C -> B (T S) C", t=x_shape0_t, s=s_hw)
            x_mask = x_mask_org

        # === final layer ===
        x = self.final_layer(x, t, x_mask, t0, x_shape0_t, s_hw)
        x = self.unpatchify(x, x_shape0_t, x_shape1_h, x_shape2_w, tx, hx, wx)

        # cast to float32 for better accuracy
        x = x.to(torch.float32)
        return x

    # forward blocks in range [start_idx, end_idx), then return input and output
    def forward_blocks_range(self, x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp, start_idx, end_idx):
        for spatial_block, temporal_block in zip(self.spatial_blocks[start_idx: end_idx],
                                                 self.temporal_blocks[start_idx: end_idx]):
            x = spatial_block(x, y, t_mlp, y_lens, x_mask, t0_mlp, t, s)
            x = temporal_block(x, y, t_mlp, y_lens, x_mask, t0_mlp, t, s)

        return x

    def forward_blocks(self, x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp, t_idx):
        if t_idx < self.cache_start_steps:
            self.use_cache = False
        else:
            self.use_cache = True

        num_blocks = len(self.spatial_blocks)
        if not self.use_cache:
            x = self.forward_blocks_range(x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp,
                                          0, num_blocks)
        else:
            # infer [0, cache_start)
            x = self.forward_blocks_range(x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp,
                                          0, self.cache_start)
            # infer [cache_start, cache_end)
            cache_end = np.minimum(self.cache_start + self.num_cache_layer, num_blocks)
            x_before_cache = x.clone()
            if t_idx % self.cache_interval == (self.cache_start_steps % 2):
                x = self.forward_blocks_range(x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp,
                                              self.cache_start, cache_end)
                self.delta_cache = x - x_before_cache
            else:
                x = x_before_cache + self.delta_cache
            # infer [cache_end, num_blocks)
            x = self.forward_blocks_range(x, y, x_mask, t, s, y_lens, t_mlp, t0_mlp,
                                          cache_end, num_blocks)
        return x

    def unpatchify(self, x, n_t, n_h, n_w, r_t, r_h, r_w):
        """
        Args:
            x (torch.Tensor): of shape [B, N, C]

        Return:
            x (torch.Tensor): of shape [B, C_out, T, H, W]
        """

        t_p, h_p, w_p = self.patch_size

        x_shape0_b = x.shape[0]
        x = x.reshape(x_shape0_b, n_t, n_h, n_w, t_p, h_p, w_p, self.out_channels)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)
        x = x.reshape(x_shape0_b, self.out_channels, n_t * t_p, n_h * h_p, n_w * w_p)

        # unpad
        x = x[:, :, :r_t, :r_h, :r_w]
        return x


def stdit3_xl_2(from_pretrained=None,
                qk_norm=True,
                enable_flash_attn=True,
                use_cache=True,
                cache_interval=2,
                cache_start=3,
                num_cache_layer=13,
                cache_start_steps=5,
                input_size=(None, None, None),
                in_channels=4,
                caption_channels=4096,
                enable_sequence_parallelism=False,
                depth=28,
                ):
    kwargs = dict(
        qk_norm=qk_norm,
        enable_flash_attn=enable_flash_attn,
        use_cache=use_cache,
        cache_interval=cache_interval,
        cache_start=cache_start,
        num_cache_layer=num_cache_layer,
        cache_start_steps=cache_start_steps,
        input_size=(None, None, None),
        in_channels=4,
        caption_channels=4096,
        enable_sequence_parallelism=enable_sequence_parallelism,
        depth=depth,
    )

    model = STDiT3.from_pretrained(from_pretrained, use_safetensors=True, **kwargs)

    return model
