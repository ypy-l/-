import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPSILON = 1e-6


def _group_count(channels):
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class UpsampleReshape_eval(nn.Module):
    def forward(self, x1, x2):
        return F.interpolate(
            x2,
            size=x1.shape[2:],
            mode="bilinear",
            align_corners=False,
        )


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super().__init__()
        padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.is_last = is_last

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        if not self.is_last:
            out = F.relu(out, inplace=True)
        return out


class DenseBlock_light(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        mid_channels = max(in_channels // 2, 1)
        self.denseblock = nn.Sequential(
            ConvLayer(in_channels, mid_channels, kernel_size, stride),
            ConvLayer(mid_channels, out_channels, 1, stride),
        )

    def forward(self, x):
        return self.denseblock(x)


class DWT_2D(nn.Module):
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) / 2.0
        lh = torch.tensor([[-1, -1], [1, 1]], dtype=torch.float32) / 2.0
        hl = torch.tensor([[-1, 1], [-1, 1]], dtype=torch.float32) / 2.0
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) / 2.0
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("filters", filters)

    def forward(self, x):
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        filters = self.filters.repeat(c, 1, 1, 1)
        out = F.conv2d(x, filters, stride=2, groups=c)
        out = out.reshape(b, c, 4, out.shape[2], out.shape[3])
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class IDWT_2D(nn.Module):
    def forward(self, ll, lh, hl, hh):
        b, c, h, w = ll.shape
        top_left = (ll - lh - hl + hh) * 0.5
        top_right = (ll - lh + hl - hh) * 0.5
        bottom_left = (ll + lh - hl - hh) * 0.5
        bottom_right = (ll + lh + hl + hh) * 0.5

        x = torch.stack([top_left, top_right, bottom_left, bottom_right], dim=2)
        x = x.reshape(b, c * 4, h, w)
        return F.pixel_shuffle(x, 2)


class WindowCrossAttention(nn.Module):
    def __init__(self, in_channels, num_heads=4, window_size=8, dropout=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = in_channels // num_heads

        assert self.head_dim * num_heads == in_channels, (
            f"in_channels ({in_channels}) must be divisible by num_heads ({num_heads})"
        )

        self.scale = self.head_dim ** -0.5

        self.proj_q = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_k = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_v = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

        self.ffn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(in_channels * 2, in_channels, 1),
        )

        self.norm1 = nn.GroupNorm(1, in_channels)
        self.norm2 = nn.GroupNorm(1, in_channels)

        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)

    def _partition(self, x, ws):
        b, c, h, w = x.shape
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws

        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")

        hp, wp = x.shape[2], x.shape[3]

        x = x.reshape(b, c, hp // ws, ws, wp // ws, ws)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, ws * ws, c)

        return x, hp, wp

    def _reverse(self, windows, ws, hp, wp, h, w):
        b = windows.shape[0] // ((hp // ws) * (wp // ws))
        c = windows.shape[2]

        x = windows.reshape(b, hp // ws, wp // ws, ws, ws, c)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)

        if hp != h or wp != w:
            x = x[:, :, :h, :w]

        return x

    def forward(self, feat_q, feat_kv):
        _, _, h, w = feat_q.shape
        residual = feat_q

        ws = min(self.window_size, h, w)

        q = self.proj_q(feat_q)
        k = self.proj_k(feat_kv)
        v = self.proj_v(feat_kv)

        q_w, hp, wp = self._partition(q, ws)
        k_w, _, _ = self._partition(k, ws)
        v_w, _, _ = self._partition(v, ws)

        n, l, _ = q_w.shape

        q_w = q_w.reshape(n, l, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_w = k_w.reshape(n, l, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v_w = v_w.reshape(n, l, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # 普通交叉注意力：不做 F.normalize，不加相对位置偏置
        attn = (q_w @ k_w.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v_w
        out = out.transpose(1, 2).reshape(n, l, self.in_channels)

        out = self._reverse(out, ws, hp, wp, h, w)
        out = self.proj_out(out)

        x = self.norm1(residual + self.drop(out))
        x = self.norm2(x + self.drop(self.ffn(x)))

        return x


class CrossModalModulation(nn.Module):
    def __init__(
        self,
        channels,
        gamma_limit=0.12,
        beta_limit=0.05,
        init_scale=-2.0,
    ):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.target_norm = nn.GroupNorm(1, channels)
        self.condition_norm = nn.GroupNorm(1, channels)
        mid = max(channels // 4, 16)
        self.mlp_fc1 = nn.Linear(channels, mid)
        self.mlp_fc2 = nn.Linear(mid, channels * 2)
        self.gamma_limit = gamma_limit
        self.beta_limit = beta_limit
        self.mix_scale = nn.Parameter(torch.tensor(init_scale))

        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

    def forward(self, target, condition):
        target_norm = self.target_norm(target)
        condition_norm = self.condition_norm(condition)
        cond = self.gap(condition_norm).flatten(1)
        params = self.mlp_fc2(F.relu(self.mlp_fc1(cond), inplace=True))
        gamma, beta = params.chunk(2, dim=1)

        # Use a small residual FiLM update instead of directly overwriting the
        # target branch, which helps suppress the black/white banding that can
        # appear once the modulation MLP becomes confident after a few epochs.
        gamma = self.gamma_limit * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta_limit * torch.tanh(beta).unsqueeze(-1).unsqueeze(-1)
        modulated = (1 + gamma) * target_norm + beta
        mix_scale = torch.sigmoid(self.mix_scale)
        return target + mix_scale * (modulated - target_norm)


class WaveletFusionBlock(nn.Module):
    def __init__(self, channels, num_heads=4, window_size=8):
        super().__init__()

        self.dwt = DWT_2D()
        self.idwt = IDWT_2D()

        self.low_freq_mod = CrossModalModulation(channels, gamma_limit=0.12, beta_limit=0.05, init_scale=-2.0)
        self.high_freq_mod = CrossModalModulation(channels, gamma_limit=0.06, beta_limit=0.02, init_scale=-3.0)

        self.low_freq_attn = WindowCrossAttention(channels, num_heads, window_size)
        self.high_freq_attn = WindowCrossAttention(channels, num_heads, window_size)

        groups = _group_count(channels)

        # gate (低频融合)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )

        # HF gate
        self.hf_gate = nn.Sequential(
            nn.Conv2d(channels * 6, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 1),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            ConvLayer(channels, channels, 3, 1),
            ConvLayer(channels, channels, 3, 1),
        )

        self.low_freq_scale = nn.Parameter(torch.tensor(0.5))
        self.high_freq_scale = nn.Parameter(torch.tensor(-1.2))
        self.refine_scale = nn.Parameter(torch.tensor(-1.2))

    @staticmethod
    def _bounded_mix(fused, base, aux, gate, scale):
        mixed = base + scale * gate * (fused - base)
        amp_limit = torch.max(torch.abs(base), torch.abs(aux)) + EPSILON
        return amp_limit * torch.tanh(mixed / amp_limit)

    def forward(self, feat_ir, feat_vi):
        _, _, h, w = feat_ir.shape

        # DWT
        ll_ir, lh_ir, hl_ir, hh_ir = self.dwt(feat_ir)
        ll_vi, lh_vi, hl_vi, hh_vi = self.dwt(feat_vi)

        # ===== LL =====
        ll_ir_mod = self.low_freq_mod(ll_ir, ll_vi)
        ll_fused = self.low_freq_attn(ll_ir_mod, ll_vi)
        ll_scale = torch.sigmoid(self.low_freq_scale)
        ll_fused = self._bounded_mix(ll_fused, ll_ir, ll_vi, 1.0, ll_scale)

        # ===== HF =====
        hf_vi = torch.cat([lh_vi, hl_vi, hh_vi], dim=0)
        hf_ir = torch.cat([lh_ir, hl_ir, hh_ir], dim=0)

        hf_vi_mod = self.high_freq_mod(hf_vi, hf_ir)
        hf_fused = self.high_freq_attn(hf_vi_mod, hf_ir)

        lh_fused, hl_fused, hh_fused = torch.chunk(hf_fused, 3, dim=0)

        hf_gate = self.hf_gate(
            torch.cat(
                [
                    torch.abs(lh_ir),
                    torch.abs(hl_ir),
                    torch.abs(hh_ir),
                    torch.abs(lh_vi),
                    torch.abs(hl_vi),
                    torch.abs(hh_vi),
                ],
                dim=1,
            )
        )

        lh_gate, hl_gate, hh_gate = torch.chunk(hf_gate, 3, dim=1)
        hf_scale = torch.sigmoid(self.high_freq_scale)

        lh_fused = self._bounded_mix(lh_fused, lh_vi, lh_ir, lh_gate, hf_scale)
        hl_fused = self._bounded_mix(hl_fused, hl_vi, hl_ir, hl_gate, hf_scale)
        hh_fused = self._bounded_mix(hh_fused, hh_vi, hh_ir, hh_gate, hf_scale)

        # IDWT
        feat_fused = self.idwt(ll_fused, lh_fused, hl_fused, hh_fused)

        if feat_fused.shape[2] != h or feat_fused.shape[3] != w:
            feat_fused = feat_fused[:, :, :h, :w]

        # gate residual
        gate = self.gate_conv(torch.cat([feat_ir, feat_vi], dim=1))
        residual = gate * feat_ir + (1.0 - gate) * feat_vi

        fused_body = feat_fused + residual

        final_scale = torch.sigmoid(self.refine_scale)
        fused_body = fused_body + final_scale * self.refine(fused_body)

        return fused_body


class WaveletFusion_network(nn.Module):
    def __init__(self, nC, num_heads=4, window_size=8):
        super().__init__()
        self.fusion_block1 = WaveletFusionBlock(nC[0], num_heads, window_size)
        self.fusion_block2 = WaveletFusionBlock(nC[1], num_heads, window_size)
        self.fusion_block3 = WaveletFusionBlock(nC[2], num_heads, window_size)
        self.fusion_block4 = WaveletFusionBlock(nC[3], num_heads, window_size)

    def forward(self, en_ir, en_vi):
        f1 = self.fusion_block1(en_ir[0], en_vi[0])
        f2 = self.fusion_block2(en_ir[1], en_vi[1])
        f3 = self.fusion_block3(en_ir[2], en_vi[2])
        f4 = self.fusion_block4(en_ir[3], en_vi[3])
        return [f1, f2, f3, f4]


class NestFuse_light2_nodense(nn.Module):
    def __init__(self, nb_filter, input_nc=1, output_nc=1, deepsupervision=False):
        super().__init__()
        self.deepsupervision = deepsupervision
        block = DenseBlock_light
        output_filter = 16
        kernel_size = 3
        stride = 1

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up_eval = UpsampleReshape_eval()

        self.conv0 = ConvLayer(input_nc, output_filter, 1, stride)
        self.DB1_0 = block(output_filter, nb_filter[0], kernel_size, 1)
        self.DB2_0 = block(nb_filter[0], nb_filter[1], kernel_size, 1)
        self.DB3_0 = block(nb_filter[1], nb_filter[2], kernel_size, 1)
        self.DB4_0 = block(nb_filter[2], nb_filter[3], kernel_size, 1)

        self.DB1_1 = block(nb_filter[0] + nb_filter[1], nb_filter[0], kernel_size, 1)
        self.DB2_1 = block(nb_filter[1] + nb_filter[2], nb_filter[1], kernel_size, 1)
        self.DB3_1 = block(nb_filter[2] + nb_filter[3], nb_filter[2], kernel_size, 1)
        self.DB1_2 = block(nb_filter[0] * 2 + nb_filter[1], nb_filter[0], kernel_size, 1)
        self.DB2_2 = block(nb_filter[1] * 2 + nb_filter[2], nb_filter[1], kernel_size, 1)
        self.DB1_3 = block(nb_filter[0] * 3 + nb_filter[1], nb_filter[0], kernel_size, 1)

        if self.deepsupervision:
            self.conv1 = ConvLayer(nb_filter[0], output_nc, 1, stride, is_last=True)
            self.conv2 = ConvLayer(nb_filter[0], output_nc, 1, stride, is_last=True)
            self.conv3 = ConvLayer(nb_filter[0], output_nc, 1, stride, is_last=True)
        else:
            self.conv_out = ConvLayer(nb_filter[0], output_nc, 1, stride, is_last=True)

    def encoder(self, x):
        x = self.conv0(x)
        x1_0 = self.DB1_0(x)
        x2_0 = self.DB2_0(self.pool(x1_0))
        x3_0 = self.DB3_0(self.pool(x2_0))
        x4_0 = self.DB4_0(self.pool(x3_0))
        return [x1_0, x2_0, x3_0, x4_0]

    def decoder_train(self, f_en):
        x1_1 = self.DB1_1(torch.cat([f_en[0], self.up(f_en[1])], 1))

        x2_1 = self.DB2_1(torch.cat([f_en[1], self.up(f_en[2])], 1))
        x1_2 = self.DB1_2(torch.cat([f_en[0], x1_1, self.up(x2_1)], 1))

        x3_1 = self.DB3_1(torch.cat([f_en[2], self.up(f_en[3])], 1))
        x2_2 = self.DB2_2(torch.cat([f_en[1], x2_1, self.up(x3_1)], 1))
        x1_3 = self.DB1_3(torch.cat([f_en[0], x1_1, x1_2, self.up(x2_2)], 1))

        if self.deepsupervision:
            return [
                torch.sigmoid(self.conv1(x1_1)),
                torch.sigmoid(self.conv2(x1_2)),
                torch.sigmoid(self.conv3(x1_3)),
            ]
        return [torch.sigmoid(self.conv_out(x1_3))]

    def decoder_eval(self, f_en):
        x1_1 = self.DB1_1(torch.cat([f_en[0], self.up_eval(f_en[0], f_en[1])], 1))

        x2_1 = self.DB2_1(torch.cat([f_en[1], self.up_eval(f_en[1], f_en[2])], 1))
        x1_2 = self.DB1_2(torch.cat([f_en[0], x1_1, self.up_eval(f_en[0], x2_1)], 1))

        x3_1 = self.DB3_1(torch.cat([f_en[2], self.up_eval(f_en[2], f_en[3])], 1))
        x2_2 = self.DB2_2(torch.cat([f_en[1], x2_1, self.up_eval(f_en[1], x3_1)], 1))
        x1_3 = self.DB1_3(torch.cat([f_en[0], x1_1, x1_2, self.up_eval(f_en[0], x2_2)], 1))

        if self.deepsupervision:
            return [
                torch.sigmoid(self.conv1(x1_1)),
                torch.sigmoid(self.conv2(x1_2)),
                torch.sigmoid(self.conv3(x1_3)),
            ]
        return [torch.sigmoid(self.conv_out(x1_3))]