"""One small shared transformer with a token head (numbers, classes) and a flow head (missing pixels, maps)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from omnimic.contracts import blur_fill, log_spectrum, standardize
from omnimic.data import FIELDS, NAMES, TASKS, WORDS
from omnimic.tasks import MODALITIES

VIEWS = ["image", "spectrum", "diffraction", "ronchigram", "map"]
MAX_VIEWS, MAX_CLASSES, MAX_MAPS = 8, 16, 2
FLOW_ZERO_SHARE = 0.5  # share of flow samples that train the direct one-step fill (t=0, zeros instead of noise)

DIRECT = -1.0  # the "time" that asks for the average picture in one step, kept apart from t=0, which is pure noise


def sincos(v: torch.Tensor, dim: int, max_period: float = 1e4) -> torch.Tensor:
    f = torch.exp(-math.log(max_period) * torch.arange(dim // 2, device=v.device) / (dim // 2))
    a = v.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def rotate(x: torch.Tensor, turn: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Turn pairs of channels of (B, heads, N, C) by angles given as (cos, sin), each (N, C/2); attention then depends on the distance between tokens."""
    a, b = x.float().chunk(2, -1)
    c, s = turn
    return torch.cat([a * c - b * s, a * s + b * c], -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, rope: bool = False):
        super().__init__()
        self.qn, self.kn = (nn.RMSNorm(d // heads), nn.RMSNorm(d // heads)) if rope else (None, None)
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, turn: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = (a.transpose(1, 2) for a in self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).unbind(2))
        if self.qn is not None:
            q, k = rotate(self.qn(q), turn).to(v.dtype), rotate(self.kn(k), turn).to(v.dtype)
        x = x + self.out(F.scaled_dot_product_attention(
            q, k, v
        ).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class GroupNorm(nn.GroupNorm):
    """GroupNorm that stays in native bf16/fp16 on CUDA instead of autocast-promoting to fp32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cuda" and x.dtype != torch.float32:
            with torch.autocast("cuda", enabled=False):
                return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)
        return super().forward(x)


class ResBlock(nn.Module):
    def __init__(self, a: int, b: int, cond: int):
        super().__init__()
        self.n1, self.c1 = GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.n2, self.c2 = GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1)
        self.film = nn.Linear(cond, 2 * b)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s, t = self.film(c)[:, :, None, None].chunk(2, 1)
        h = self.n2(self.c1(F.silu(self.n1(x)))) * (1 + s) + t
        return self.skip(x) + self.c2(F.silu(h))


class BasicBlock(nn.Module):
    """The residual block of a ResNet, with group norm."""

    def __init__(self, a: int, b: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(GroupNorm(8, a), nn.GELU(), nn.Conv2d(a, b, 3, stride, 1),
                                  GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Conv2d(a, b, stride, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        even = x if isinstance(self.skip, nn.Identity) or not (h % 2 or w % 2) else F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        return self.skip(even) + self.body(x)


class FlowHead(nn.Module):
    """U-Net on 4x4 pixel-unshuffled patches: noisy picture(s), mask, up to 8 input views, t, names, features -> velocity.

    Draws up to MAX_MAPS channels in one pass; unused output channels are ignored by the caller.
    """

    def __init__(self, d: int, w: tuple[int, int] = (64, 128), cond: int = 128):
        super().__init__()
        b, c = w
        self.cond = cond
        self.t_mlp = nn.Sequential(nn.Linear(cond, cond), nn.SiLU(), nn.Linear(cond, cond), nn.SiLU())
        self.name = nn.Linear(MAX_MAPS * d, cond)
        self.inp = nn.Conv2d(16 * (MAX_MAPS + 1 + MAX_VIEWS), b, 3, padding=1)
        self.e1, self.d1 = ResBlock(b, b, cond), nn.Conv2d(b, c, 3, 2, 1)
        self.e2, self.d2 = ResBlock(c, c, cond), nn.Conv2d(c, c, 3, 2, 1)
        self.ctx = nn.Conv2d(d, c, 1)
        self.m1, self.m2 = ResBlock(c, c, cond), ResBlock(c, c, cond)
        self.u2 = ResBlock(c, c, cond)
        self.up1, self.u1 = nn.Conv2d(c, b, 1), ResBlock(b, b, cond)
        self.out = nn.Sequential(GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, 16 * MAX_MAPS, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, xt, views, obs, t, feat, name, fine=None) -> torch.Tensor:
        c = self.t_mlp(sincos(t * 1000, self.cond)) + self.name(name)
        if xt.shape[1] < MAX_MAPS:
            xt = F.pad(xt, (0, 0, 0, 0, 0, MAX_MAPS - xt.shape[1]))
        if views.shape[1] < MAX_VIEWS:
            views = F.pad(views, (0, 0, 0, 0, 0, MAX_VIEWS - views.shape[1]))
        h1 = self.inp(F.pixel_unshuffle(torch.cat([xt, obs, views], 1), 4))
        h1 = self.e1(h1 if fine is None else h1 + fine[0], c)
        h2 = self.d1(h1)
        h2 = self.e2(h2 if fine is None else h2 + fine[1], c)
        h = self.d2(h2)
        ctx = self.ctx(feat)
        if ctx.shape[-2:] != h.shape[-2:]:
            ctx = F.interpolate(ctx, h.shape[-2:], mode="bilinear")
        h = self.m2(self.m1(h + ctx, c), c)
        h = self.u2(F.interpolate(h, scale_factor=2.0) + h2, c)
        h = self.u1(F.interpolate(self.up1(h), scale_factor=2.0) + h1, c)
        return F.pixel_shuffle(self.out(h), 4).float()


class OmniMic(nn.Module):
    def __init__(self, d: int = 192, depth: int = 6, heads: int = 3, endpoint: bool = False, one_stem: bool = False,
                 flow_maps: bool = False, pure_flow: bool = False, head: int = 64,
                 fine: bool = False, rope: bool = False):
        super().__init__()
        self.d, self.endpoint, self.flow_maps, self.pure_flow = d, endpoint, flow_maps or pure_flow, pure_flow
        self.rope = rope
        self.stem = self._stem(d)
        self.spectrum_stem = self.stem if one_stem else self._stem(d)  # ring patterns look nothing like images
        self.modality = nn.Embedding(len(MODALITIES), d)
        self.field = nn.Embedding(len(FIELDS), d)
        self.field_state = nn.Embedding(3, d)  # known, unknown, not relevant
        self.view_emb = nn.Embedding(len(VIEWS), d)
        self.index_emb = nn.Embedding(MAX_VIEWS, d)
        words = [WORDS.get(n, [n]) for n in NAMES]
        vocabulary = list(dict.fromkeys(w for ws in words for w in ws))
        self.word_emb = nn.Embedding(len(vocabulary), d)
        self.register_buffer("name_words", torch.tensor([[float(v in ws) for v in vocabulary] for ws in words]))
        self.value = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.class_value = nn.Linear(MAX_CLASSES, d)
        self.state = nn.Embedding(3, d)  # 0 known, 1 unknown, 2 own guess
        self.blocks = nn.ModuleList([Block(d, heads, rope) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.number_head = nn.Linear(d, len(NAMES))  # one shared output was 7 to 10% worse on Ronchigrams and Kikuchi patterns
        self.class_head = nn.Linear(d, MAX_CLASSES)
        self.flow = FlowHead(d, (head, 2 * head))
        self.fine = nn.ModuleList([nn.Conv2d(64, head, 1), nn.Conv2d(128, 2 * head, 1)]) if fine else None  # the stem's features at 1/4 and 1/8 size
        for e in (self.view_emb, self.index_emb, self.word_emb, self.state, self.modality, self.field, self.field_state):
            nn.init.normal_(e.weight, std=0.02)

    @classmethod
    def from_run(cls, run) -> tuple[OmniMic, dict]:
        """The averaged weights of a run folder, and its settings."""
        ck = torch.load(f"{run}/model.pt", map_location="cpu", weights_only=False)
        assert ck["names"] == NAMES, "the run used other names"
        a = ck["args"]
        m = cls(a["width"], a["depth"], heads=a["width"] // 64, endpoint=a["endpoint"], one_stem=a["one_stem"],
                flow_maps=a["flow_maps"], pure_flow=a["pure_flow"], head=a["head"], fine=a.get("fine", False), rope=a.get("rope", False))
        m.load_state_dict(ck["ema"])
        return m, a

    def _stem(self, d: int) -> nn.Sequential:
        """A small ResNet-18-style network: one token per 16x16 pixels."""
        return nn.Sequential(
            nn.Conv2d(4, 64, 7, 2, 3), BasicBlock(64, 64, 2), BasicBlock(64, 64), BasicBlock(64, 128, 2),
            BasicBlock(128, 128), BasicBlock(128, 256, 2), BasicBlock(256, 256), GroupNorm(8, 256), nn.GELU(),
            nn.Conv2d(256, d, 1))

    def _describe(self, meta) -> torch.Tensor:
        """The shared description of the image: one token for the modality and one per field."""
        kind, value, state = meta
        fields = self.field.weight + self.field_state(state) + self.value(value[..., None]) * (state == 0)[..., None]
        return torch.cat([self.modality(kind)[:, None], fields], 1)

    def _pos(self, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        py = sincos(torch.arange(gh, device=device), self.d // 2)[:, None].expand(gh, gw, -1)
        px = sincos(torch.arange(gw, device=device), self.d // 2)[None].expand(gh, gw, -1)
        return torch.cat([py, px], -1).reshape(1, gh * gw, -1)

    def _angles(self, grids: list[tuple[int, int]], n: int, device: torch.device) -> torch.Tensor:
        """Rotary angles (tokens, channels of a head / 2): half follow the row, half the column; 0 for tokens without a place."""
        c = self.d // self.blocks[0].heads // 4
        f = 100.0 ** (-torch.arange(c, device=device) / c)
        a = torch.cat([torch.cat([(torch.arange(h, device=device)[:, None, None] * f).expand(h, w, c),
                                  (torch.arange(w, device=device)[None, :, None] * f).expand(h, w, c)], -1).reshape(h * w, 2 * c) for h, w in grids])
        return F.pad(a, (0, 0, 0, n - len(a)))

    def _run_blocks(self, h: torch.Tensor, turn: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        for block in self.blocks:
            h = block(h, turn)
        return self.norm(h)

    def _view(self, x, obs, guess, kind: str, n_views: int = 1, fine: bool = False) -> tuple[torch.Tensor, tuple[int, int]]:
        if obs is None:
            o, z = torch.ones_like(x), torch.zeros_like(x)
            inp = torch.cat([x, o, z, z], 1)
        else:
            g = torch.zeros_like(x) if guess is None else guess
            gm = torch.zeros_like(x) if guess is None else 1 - obs
            inp = torch.cat([x * obs, obs, g * gm, gm], 1)
        stem, self._fine = self.spectrum_stem if kind == "spectrum" else self.stem, None
        if self.fine and fine:  # keep the sharp features of the first view for the drawing head
            h4 = stem[:3](inp)
            h8 = stem[3:5](h4)
            h = stem[5:](h8)
            fine_maps = [p(v[::n_views]) for p, v in zip(self.fine, (h4, h8))]
        else:
            h = stem(inp)
        gh, gw = h.shape[-2:]
        tok = h.permute(0, 2, 3, 1).reshape(-1, gh * gw, self.d) + self._pos(gh, gw, x.device)
        tok = tok + self.view_emb.weight[VIEWS.index(kind)]
        if n_views > 1:
            tok = (tok.view(-1, n_views, gh * gw, self.d) + self.index_emb.weight[:n_views][None, :, None]).flatten(1, 2)
        else:
            tok = tok + self.index_emb.weight[0]
        if self.fine and fine:
            self._fine = fine_maps
        return tok, (gh, gw)

    def _names(self, names) -> torch.Tensor:
        return self.name_words[[NAMES.index(n) for n in names]] @ self.word_emb.weight

    def encode(self, b: dict, guess: dict | None):
        """One backbone pass. `guess` is the output of the previous pass: {"fill", "numbers", "probs", "map"}."""
        spec, x, obs = TASKS[b["task"]], b["x"], b["obs"]
        B, V, H, W = x.shape
        g = guess or {}
        pictures = ["fill"] if obs is not None else b.get("pictures") or list(spec["maps"])
        fill = g.get("fill")
        ov, fv = (None if a is None else a.expand(-1, V, -1, -1).reshape(B * V, 1, H, W) for a in (obs, fill))
        t0, grid = self._view(x.reshape(B * V, 1, H, W), ov, fv, spec["view"], V, fine=True)
        fine = self._fine
        toks, grids = [t0], [grid] * V  # the pictures come first, then the tokens without a place
        n_first = grid[0] * grid[1]
        if (b["task"] == "ctf" or spec.get("spectrum")) and (obs is None or fill is not None):  # needs every pixel, measured or guessed
            full = x if obs is None else standardize(torch.where(obs > 0, x, fill))
            t, g2 = self._view(log_spectrum(full.reshape(B * V, 1, H, W)), None, None, "spectrum", V)
            toks.append(t)
            grids += [g2] * V
        if guess and "map" in guess:
            for m, e in zip(g["map"].split(1, 1), self._names(pictures)):
                toks.append(self._view(m, None, None, "map")[0] + e)
                grids.append(grid)
        toks.append(self._describe(b["meta"]))
        if b["known"] is not None:
            names = [n for n in spec["known"] if not n.startswith("_")]
            toks.append(self._names(names) + self.state.weight[0] + self.value(b["known"][..., None]))
        unknown = self.state.weight[2 if guess else 1]
        ask, classes = spec["ask"], spec["classes"]
        if pictures:
            toks.append((self._names(pictures) + self.state.weight[1]).expand(B, -1, -1))
        if ask:
            e = (self._names(ask) + unknown).expand(B, -1, -1)
            toks.append(e + self.value(g["numbers"][..., None]) if guess else e)
        if classes:
            e = (self._names(classes) + unknown).expand(B, -1, -1)
            toks.append(e + self.class_value(g["probs"]) if guess else e)
        h = torch.cat(toks, 1)
        angle = self._angles(grids, h.shape[1], h.device) if self.rope else None
        turn = None if angle is None else (angle.cos(), angle.sin())
        h = self._run_blocks(h, turn)
        feat = h[:, :n_first].reshape(B, *grid, self.d).permute(0, 3, 1, 2)
        h = h[:, h.shape[1] - len(ask) - len(classes) :]
        numbers = logits = None
        if ask:
            numbers = self.number_head(h[:, : len(ask)]).float()[:, range(len(ask)), [NAMES.index(n) for n in ask]]
        if classes:
            size = torch.tensor(list(classes.values()), device=x.device)[:, None]
            unused = torch.arange(MAX_CLASSES, device=x.device) >= size
            logits = self.class_head(h[:, len(ask) :]).float().masked_fill(unused, -1e4)
        self._fine = fine
        return feat, numbers, logits

    def draw(self, b: dict, feat: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Flow velocity for the missing pixels, or for all maps of the task in one pass."""
        x, obs = b["x"], b["obs"]
        if obs is not None:
            names = self._names(["fill"])
            xt_in, views, o = torch.where(obs > 0, x, xt), x * obs, obs
        else:
            names = self._names(b.get("pictures") or TASKS[b["task"]]["maps"])
            xt_in, views, o = xt, x, torch.zeros_like(x[:, :1])
        C = xt_in.shape[1]
        name = F.pad(names, (0, 0, 0, MAX_MAPS - len(names))).reshape(1, -1)
        return self.flow(xt_in, views, o, t, feat, name, self._fine)[:, :C]

    def mean_picture(self, b: dict, feat: torch.Tensor) -> torch.Tensor:
        """One step from zeros at t=0: the average picture. Measured pixels are kept."""
        target = b["x"] if b["obs"] is not None else b["map"]
        v = self.draw(b, feat, torch.zeros_like(target), torch.full((len(target),), DIRECT, device=target.device))
        return v if b["obs"] is None else torch.where(b["obs"] > 0, b["x"], v)

    def forward(self, b: dict, passes: int = 1, blur_guess: bool = False, train_flow: bool = False,
                steps: int = 1) -> dict:
        """Recycle `passes` times; only the last pass has gradients. `blur_guess` recycles a blur fill instead."""
        guess = None
        picture = "fill" if b["obs"] is not None else "map" if b["map"] is not None else None
        for p in range(passes):
            last = p == passes - 1
            with torch.set_grad_enabled(last and torch.is_grad_enabled()):
                feat, numbers, logits = self.encode(b, guess)
                out = {"numbers": numbers, "logits": logits}
                if picture and last and train_flow:
                    out["flow_loss"] = self._flow_loss(b, feat)
                elif picture == "fill" and blur_guess and not last:
                    out["fill"] = blur_fill(b["x"], b["obs"])
                elif picture:
                    out[picture] = self._picture(b, feat, steps if last else 1, last)
                guess = {**out, "probs": None if logits is None else logits.softmax(-1)}
        return out

    def _picture(self, b: dict, feat: torch.Tensor, steps: int, last: bool) -> torch.Tensor:
        if self.pure_flow:  # always from noise; a quick sample is enough to recycle
            return self.sample(b, feat, 20 if last else 5)
        return self.mean_picture(b, feat) if steps == 1 else self.sample(b, feat, steps)

    def sample(self, b: dict, feat: torch.Tensor, steps: int) -> torch.Tensor:
        """Flow from noise to one plausible picture in `steps` Euler steps. Measured pixels are kept."""
        x = torch.randn_like(b["x"] if b["obs"] is not None else b["map"])
        for i in range(steps):
            t = torch.full((len(x),), i / steps, device=x.device)
            v = self.draw(b, feat, x, t)
            x = x + ((v - x) / (steps - i) if self.endpoint else v / steps)
        return x if b["obs"] is None else torch.where(b["obs"] > 0, b["x"], x)

    def _flow_loss(self, b: dict, feat: torch.Tensor) -> torch.Tensor:
        """Velocity error on the pixels to predict: half direct (zeros at t=0), half flow. Maps are direct only by default."""
        x1, weight = (b["x"], 1 - b["obs"]) if b["obs"] is not None else (b["map"], b["valid"])
        weight = torch.ones_like(x1) if weight is None else weight.expand_as(x1)
        direct = 0.0 if self.pure_flow else FLOW_ZERO_SHARE if b["obs"] is not None or self.flow_maps or TASKS[b["task"]].get("flow") else 1.0
        zero = torch.rand(len(x1), device=x1.device) < direct
        n, dev = len(x1), x1.device
        t = torch.where(torch.rand(n, device=dev) < 0.2, torch.rand(n, device=dev), torch.sigmoid(torch.randn(n, device=dev)))
        t = torch.where(zero, 0.0, t)
        tv, x0 = t[:, None, None, None], torch.randn_like(x1) * (~zero)[:, None, None, None]
        v = self.draw(b, feat, (1 - tv) * x0 + tv * x1, torch.where(zero, DIRECT, t))
        n = weight.sum((1, 2, 3)).clamp_min(1)
        if self.endpoint:  # the head draws the clean picture; as a velocity that error counts 1 / (1 - t)^2
            err = ((v - x1) ** 2 * weight).sum((1, 2, 3)) / n / (1 - t).clamp_min(0.2) ** 2
        else:
            err = ((v - (x1 - x0)) ** 2 * weight).sum((1, 2, 3)) / n
        if b["obs"] is not None:  # energy is about 1; up to 100 when the measured part is almost flat
            err = err / ((x1**2 * weight).sum((1, 2, 3)) / n).clamp_min(1)
        return err.mean()
