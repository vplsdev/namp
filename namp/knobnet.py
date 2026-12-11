"""Knob-conditioned A2 whose knob effects fold into plain A2 weights ("bakeable").

Runtime model: a stock A2 WaveNet (Full = 8 ch, Lite = 3 ch). A small MLP maps
the knob positions to, for every layer j and channel:
    s1_j (pre-activation scale), t1_j (pre-activation shift), t2_j (post-activation shift)
The layer computes
    z = conv(x) + b + mixin(audio);  a = LeakyReLU(s1 * z + t1) + t2
Because these depend on the knobs only (never on audio), they fold exactly into
the A2 weights:
    conv.weight, mixin.weight *= s1;  conv.bias = s1 * b + t1
    layer1x1.bias += W1 @ t2;  head_rechannel.bias += sum_taps(Wh) @ sum_j(t2_j)
So a player recomputes A2 weights when a knob moves ("bake") and then runs a
plain A2 network per sample: same CPU as a snapshot, on any A2-capable engine.

For compatibility with the rest of namp, forward() takes the same (B, 1 + K, L)
layout as the input-channel models: [audio, knob_1, ..., knob_K].
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from . import model as M


class KnobA2(nn.Module):
    """Bakeable knob-conditioned A2 (see the module docstring).

    n_knobs: number of control inputs (knobs and switches, 0..1). channels: A2 width (8 = Full,
    3 = Lite). hidden: knob MLP width. out_gain: learn a signed output gain. switch_bases: input
    indices whose on/off combinations get their own base weights. mix: number of knob-mixed
    weight change sets (.namp 1.1); cannot be combined with switch_bases.
    """

    def __init__(self, n_knobs: int, channels: int = 8, hidden: int = 64, out_gain: bool = False,
                 switch_bases: list[int] | None = None, mix: int = 0):
        super().__init__()
        base, base_config = M.build(0, channels)
        self.base = base
        # switch_bases: indices of switch inputs; each on/off combination gets its own base A2
        # weights (a switch often changes the circuit, not just a setting). Runtime unchanged:
        # a player bakes from the base that matches the switches. Combination id = sum(bit_i << i).
        self.switch_idx = list(switch_bases or [])
        self.extra_bases = nn.ModuleList(copy.deepcopy(base) for _ in range(2 ** len(self.switch_idx) - 1))
        self.base_config = base_config
        self.n_knobs = n_knobs
        self.channels = channels
        self.hidden = hidden
        # out_gain: two extra MLP outputs (a, b) giving a signed output gain g = exp(a) * b that
        # bakes into head_rechannel (weight and bias *= g). exp(a) lets knobs like master move the
        # level by tens of dB; b (starts at 1) lets switches flip polarity (e.g. an extra
        # inverting gain stage), which a shared network otherwise averages to silence.
        self.out_gain = out_gain
        la = self._la
        self.n_layers = len(la._layers)
        self.mlp = nn.Sequential(
            nn.Linear(n_knobs, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3 * self.n_layers * channels + 2 * int(out_gain)),
        )
        # Start as the plain base network: s1 = 1, t1 = t2 = 0
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if out_gain:
            with torch.no_grad():
                self.mlp[-1].bias[-1] = 1.0  # g = exp(0) * 1
        # mix: weight mixing. The knobs also change the weights themselves: every conv, layer1x1
        # and head_rechannel weight becomes W0 + sum_m c_m(knobs) * D_m, with `mix` learned
        # change sets D_m (start at zero: a fresh model equals the FiLM-only one) and c from a
        # second MLP. Still bakeable: a player computes the weights once per knob change.
        self.mix = int(mix)
        if self.mix:
            if self.switch_idx:
                raise ValueError("mix and switch_bases cannot be combined")
            la0 = self._la
            self.d_conv = nn.ParameterList(nn.Parameter(torch.zeros(self.mix, *layer.conv.weight.shape))
                                           for layer in la0._layers)
            self.d_1x1 = nn.ParameterList(nn.Parameter(torch.zeros(self.mix, *layer._layer1x1.weight.shape))
                                          for layer in la0._layers)
            self.d_head = nn.Parameter(torch.zeros(self.mix, *la0._head_rechannel.weight.shape))
            self.mix_mlp = nn.Sequential(nn.Linear(n_knobs, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                         nn.GELU(), nn.Linear(hidden, self.mix))

    @property
    def _la(self):
        assert len(self.base._layer_arrays) == 1, "A2 has a single layer array"
        return self.base._layer_arrays[0]

    def combo(self, knobs: torch.Tensor) -> torch.Tensor:
        """(B, K) -> (B,) switch-combination id (0 when there are no switch bases)"""
        cid = torch.zeros(knobs.shape[0], dtype=torch.long, device=knobs.device)
        for bit, i in enumerate(self.switch_idx):
            cid = cid + (knobs[:, i] > 0.5).long() * (1 << bit)
        return cid

    def base_for(self, cid: int):
        """The base A2 network for switch combination `cid` (see combo)."""
        return self.base if cid == 0 else self.extra_bases[cid - 1]

    @property
    def receptive_field(self) -> int:
        """Input samples needed per output sample (same as the base A2)."""
        return self.base.receptive_field

    def film(self, knobs: torch.Tensor):
        """(B, K) -> s1, t1, t2 each (B, layers, C), gain_log (B,), gain_scale (B,)"""
        raw = self.mlp(knobs)
        n = 3 * self.n_layers * self.channels
        out = raw[:, :n].view(-1, 3, self.n_layers, self.channels)
        if self.out_gain:
            a, b = raw[:, n], raw[:, n + 1]
        else:
            a, b = torch.zeros_like(raw[:, 0]), torch.ones_like(raw[:, 0])
        return 1.0 + out[:, 0], out[:, 1], out[:, 2], a, b

    def gain(self, knobs: torch.Tensor) -> torch.Tensor:
        """(B, K) -> (B,) signed output gain exp(gain_log) * gain_scale."""
        _, _, _, a, b = self.film(knobs)
        return torch.exp(a) * b

    def forward(self, xin: torch.Tensor, gain_log: torch.Tensor | None = None) -> torch.Tensor:
        """gain_log: optional (B,) override of the predicted gain_log. Training passes each
        setting's measured log level ("teacher forcing"), so the waveform part learns at unit
        level while gain_log is fitted separately; otherwise quiet settings make shrinking the
        gain toward 0 the easy way out, which then starves the rest of the network of gradient."""
        audio = xin[:, :1]
        knobs = xin[:, 1:, 0]
        s1, t1, t2, a, b = self.film(knobs)
        g = torch.exp(a if gain_log is None else gain_log) * b
        if self.mix:
            return self._run_mixed(audio, self.mix_mlp(knobs), s1, t1, t2, g)
        if not self.switch_idx:
            return self._run(self.base, audio, s1, t1, t2, g)
        cid = self.combo(knobs)
        out = None
        for c in torch.unique(cid).tolist():
            sel = (cid == c).nonzero(as_tuple=True)[0]
            y = self._run(self.base_for(c), audio[sel], s1[sel], t1[sel], t2[sel], g[sel])
            if out is None:
                out = y.new_zeros((audio.shape[0],) + tuple(y.shape[1:]))
            out[sel] = y
        return out

    def _run(self, base, audio, s1, t1, t2, g):
        la = base._layer_arrays[0]
        c = audio
        out_len = audio.shape[2] - (la._receptive_field_no_head_rechannel - 1)
        x = la._rechannel(audio)
        head = None
        for j, layer in enumerate(la._layers):
            zconv = layer.conv(x)
            z = zconv + layer._input_mixer(c)[:, :, -zconv.shape[2]:]
            z = s1[:, j, :, None] * z + t1[:, j, :, None]
            a = layer._activation(z) + t2[:, j, :, None]
            lo = layer._layer1x1(a)
            term = a[:, :, -out_len:]
            head = term if head is None else head[:, :, -out_len:] + term
            x = x[:, :, -lo.shape[2]:] + lo
        y = la._head_rechannel(head) * g[:, None, None]
        y = base._head_scale * y
        return y if base._head is None else base._head(y)

    @staticmethod
    def _wmix(w0: torch.Tensor, d: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Per-sample weights (B, *w0.shape) = w0 + sum_m c[b, m] * d[m]"""
        return w0 + torch.einsum("bm,m...->b...", c, d)

    @staticmethod
    def _conv(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, dilation: int) -> torch.Tensor:
        """Conv1d with a different weight per batch item: x (B, Cin, L), w (B, Cout, Cin, K)."""
        B, cin, L = x.shape
        cout = w.shape[1]
        y = F.conv1d(x.reshape(1, B * cin, L), w.reshape(B * cout, cin, w.shape[3]), dilation=dilation, groups=B)
        y = y.view(B, cout, -1)
        return y if bias is None else y + bias[None, :, None]

    def _run_mixed(self, audio, c, s1, t1, t2, g):
        la = self._la
        cin = audio
        out_len = audio.shape[2] - (la._receptive_field_no_head_rechannel - 1)
        x = la._rechannel(audio)
        head = None
        for j, layer in enumerate(la._layers):
            wc = self._wmix(layer.conv.weight, self.d_conv[j], c)
            zconv = self._conv(x, wc, layer.conv.bias, layer.conv.dilation[0])
            z = zconv + layer._input_mixer(cin)[:, :, -zconv.shape[2]:]
            z = s1[:, j, :, None] * z + t1[:, j, :, None]
            a = layer._activation(z) + t2[:, j, :, None]
            w1 = self._wmix(layer._layer1x1.weight, self.d_1x1[j], c)
            lo = self._conv(a, w1, layer._layer1x1.bias, 1)
            term = a[:, :, -out_len:]
            head = term if head is None else head[:, :, -out_len:] + term
            x = x[:, :, -lo.shape[2]:] + lo
        hr = la._head_rechannel
        y = self._conv(head, self._wmix(hr.weight, self.d_head, c), hr.bias, hr.dilation[0]) * g[:, None, None]
        y = self.base._head_scale * y
        return y if self.base._head is None else self.base._head(y)

    @torch.no_grad()
    def bake(self, knobs: list[float]):
        """Return a plain NAM A2 WaveNet with the knob effects folded into its weights."""
        k = torch.tensor([knobs], dtype=torch.float32, device=next(self.parameters()).device)
        s1, t1, t2, a, b = (v[0] for v in self.film(k))
        g = torch.exp(a) * b
        net = copy.deepcopy(self.base_for(int(self.combo(k)[0]))).eval()
        la = net._layer_arrays[0]
        if self.mix:
            cm = self.mix_mlp(k)
            for j, layer in enumerate(la._layers):
                layer.conv.weight.copy_(self._wmix(layer.conv.weight, self.d_conv[j], cm)[0])
                layer._layer1x1.weight.copy_(self._wmix(layer._layer1x1.weight, self.d_1x1[j], cm)[0])
            la._head_rechannel.weight.copy_(self._wmix(la._head_rechannel.weight, self.d_head, cm)[0])
        t2_total = torch.zeros_like(t2[0])
        for j, layer in enumerate(la._layers):
            layer.conv.weight.mul_(s1[j][:, None, None])
            layer._input_mixer.weight.mul_(s1[j][:, None, None])
            layer.conv.bias.mul_(s1[j]).add_(t1[j])
            layer._layer1x1.bias.add_(layer._layer1x1.weight[:, :, 0] @ t2[j])
            t2_total += t2[j]
        la._head_rechannel.bias.add_(la._head_rechannel.weight.sum(dim=2) @ t2_total)
        la._head_rechannel.weight.mul_(g)
        la._head_rechannel.bias.mul_(g)
        return net

    def runtime_config(self) -> dict:
        """The A2 config the baked network uses."""
        return copy.deepcopy(self.base_config)
