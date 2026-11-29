"""Additive noise models operating on torch batches ``(B, C, L)``.

SNR definitions
---------------
relative : P_noise = P_signal(window, channel) / 10^(SNR/10)
           (common in the literature; noise scales with each window -> the
           amplitude of the noisy window still encodes the clean amplitude).
absolute : P_noise = P_ref(channel) / 10^(SNR/10) with P_ref = mean clean power
           of the TRAINING set (fixed sensor noise floor). More realistic and
           removes the amplitude shortcut.

Noise types: ``white`` (Gaussian), ``pink`` (1/f power), ``impulsive``
(Bernoulli-Gaussian impulses on a small Gaussian floor), all normalised to the
requested power.

``impacts`` (v10.4, TRAINING augmentation only - experiment E2): sparse, randomly
decaying impact bursts (Poisson-like arrivals, rate ~1e-3/sample, random sign,
log-normal amplitudes, exponential decay over a few samples, random oscillation)
on a Gaussian floor. It is deliberately a DIFFERENT impulse model from the
``impulsive`` test noise (i.i.d. single-sample spikes, p = 0.01, fixed scale), so
an E2 model is evaluated on an impulse model it never saw during training.

``harmonic`` (v10.5, TEST only): periodic interference of a gear stage - a mesh tone at a random
normalised frequency f_m in [0.02, 0.12] cycles/sample with harmonics 2 f_m and 3 f_m, each amplitude-
modulated at a random shaft rate f_m / Z (Z = 18..40 teeth) -> sidebands at k f_m +- f_m/Z, random phases,
plus a weak Gaussian floor (10 % of the power). Parameters are drawn per (window, channel).

``recorded`` (v10.5, TEST only): real machine vibration recorded on another machine (by default the
healthy experiments of the NREL wind-turbine gearbox, resampled to the target sampling rate; see
``phyq/data/noise_bank.py``). Random crops of the standardised recording are used as noise.

Evaluation noise is **deterministic**: generated on CPU from a generator seeded
by ``(base_seed, snr, type, batch_id)``. With a fixed evaluation order and batch
size, every model sees the identical noisy test set -> paired tests.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Optional, Sequence

import numpy as np
import torch


def _impact_bursts(shape, gen: Optional[torch.Generator], device, rate: float = 1e-3, klen: int = 24) -> torch.Tensor:
    """Train-only impulse model (see module docstring): decaying oscillating bursts + Gaussian floor."""
    B, C, L = shape
    floor = 0.2 * torch.randn(shape, generator=gen, device=device)
    spikes = (torch.rand(shape, generator=gen, device=device) < rate).float()
    amp = torch.exp(0.75 * torch.randn(shape, generator=gen, device=device))          # log-normal amplitudes
    sign = torch.where(torch.rand(shape, generator=gen, device=device) < 0.5, -1.0, 1.0)
    drive = spikes * amp * sign
    # one random burst shape per call: exp decay (tau 2..8 samples) x cosine (random normalised frequency)
    u = torch.rand(2, generator=gen, device=device)
    tau = 2.0 + 6.0 * float(u[0])
    f = 0.05 + 0.35 * float(u[1])
    t = torch.arange(klen, device=device, dtype=torch.float32)
    k = torch.exp(-t / tau) * torch.cos(2 * torch.pi * f * t)
    burst = torch.nn.functional.conv1d(drive.view(B * C, 1, L), k.flip(0).view(1, 1, -1), padding=klen - 1)
    burst = burst[..., :L].view(B, C, L)
    return floor + 8.0 * burst


_RECORDED_BANK: Optional[torch.Tensor] = None


def set_recorded_bank(bank) -> None:
    """Register the 1-D noise recording used by kind='recorded' (None to clear)."""
    global _RECORDED_BANK
    _RECORDED_BANK = None if bank is None else torch.as_tensor(bank, dtype=torch.float32).flatten().contiguous()


def _harmonic(shape, gen: Optional[torch.Generator], device) -> torch.Tensor:
    B, C, L = shape
    t = torch.arange(L, device=device, dtype=torch.float32).view(1, 1, L)
    fm = 0.02 + 0.10 * torch.rand(B, C, 1, generator=gen, device=device)
    z = torch.randint(18, 41, (B, C, 1), generator=gen, device=device).float()
    fs = fm / z
    n = torch.zeros(shape, device=device)
    for k, a in ((1, 1.0), (2, 0.5), (3, 0.25)):
        ph = 2 * torch.pi * torch.rand(B, C, 1, generator=gen, device=device)
        ph_m = 2 * torch.pi * torch.rand(B, C, 1, generator=gen, device=device)
        depth = 0.3 + 0.5 * torch.rand(B, C, 1, generator=gen, device=device)
        n = n + a * (1 + depth * torch.cos(2 * torch.pi * fs * t + ph_m)) * torch.cos(2 * torch.pi * k * fm * t + ph)
    n = n / n.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return 0.9487 * n + 0.3162 * torch.randn(shape, generator=gen, device=device)   # 90 % / 10 % power


def _recorded(shape, gen: Optional[torch.Generator], device) -> torch.Tensor:
    B, C, L = shape
    if _RECORDED_BANK is None:
        raise RuntimeError("noise type 'recorded' needs a noise recording: set eval.recorded_noise "
                           "(see phyq/data/noise_bank.py)")
    bank = _RECORDED_BANK
    if bank.numel() < 2 * L:
        raise RuntimeError(f"recorded noise bank too short ({bank.numel()} samples) for windows of {L}")
    start = torch.randint(0, bank.numel() - L, (B * C,), generator=gen, device="cpu")
    idx = start.view(-1, 1) + torch.arange(L).view(1, -1)
    return bank[idx].view(B, C, L).to(device)


def _parameterized_noise(shape, kind: str, gen: Optional[torch.Generator], device) -> Optional[torch.Tensor]:
    """Float64 CPU generation for heavy-tailed families; legacy generators are untouched."""
    sas = re.fullmatch(r"sas(0(?:\.\d+)?|1(?:\.\d+)?|2(?:\.0+)?)", kind)
    ca = re.fullmatch(r"classa(0?\.\d+|1(?:\.0+)?)_(0?\.\d+|1(?:\.0+)?)", kind)
    student = re.fullmatch(r"student(0?\.\d+|1(?:\.\d+)?|2(?:\.\d+)?|3(?:\.\d+)?|5(?:\.\d+)?)", kind)
    if not (sas or ca or student):
        return None
    if gen is None:
        seed = int(torch.randint(0, 2**63 - 1, (1,)).item())
    else:
        seed = int(torch.randint(0, 2**63 - 1, (1,), generator=gen, device="cpu").item())
    rng = np.random.default_rng(seed)
    B, C, L = shape
    if sas:
        alpha = float(sas.group(1))
        if not (0 < alpha <= 2):
            raise ValueError(f"SαS alpha must be in (0, 2], got {alpha}")
        v = rng.uniform(-np.pi / 2, np.pi / 2, size=(B, C, L))
        w = rng.exponential(1.0, size=(B, C, L))
        if abs(alpha - 1.0) < 1e-12:
            arr = np.tan(v)
        elif abs(alpha - 2.0) < 1e-12:
            arr = np.sqrt(2.0) * rng.standard_normal((B, C, L))
        else:
            arr = (np.sin(alpha * v) / np.cos(v) ** (1.0 / alpha)
                   * (np.cos((1.0 - alpha) * v) / w) ** ((1.0 - alpha) / alpha))
        arr = np.clip(arr, -1e15, 1e15)  # finite compute guard; declared truncation of the far tail
    elif ca:
        A, Gamma = map(float, ca.groups())
        if A <= 0 or Gamma <= 0:
            raise ValueError(f"Class-A parameters must be positive, got A={A}, Gamma={Gamma}")
        m = rng.poisson(A, size=(B, C, L))
        var = (m / A + Gamma) / (1.0 + Gamma)
        arr = rng.standard_normal((B, C, L)) * np.sqrt(var)
    else:
        nu = float(student.group(1))
        if nu <= 0:
            raise ValueError(f"Student-t degrees of freedom must be positive, got nu={nu}")
        arr = rng.standard_t(nu, size=(B, C, L))
    arr = np.clip(np.asarray(arr, dtype=np.float64), -1e15, 1e15)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def _unit_noise(shape, kind: str, gen: Optional[torch.Generator], device, impulse_p: float = 0.01) -> torch.Tensor:
    B, C, L = shape
    parameterized = _parameterized_noise(shape, kind, gen, device)
    if parameterized is not None:
        n = parameterized
    elif kind == "white":
        n = torch.randn(shape, generator=gen, device=device)
    elif kind == "pink":
        w = torch.randn(shape, generator=gen, device=device)
        W = torch.fft.rfft(w, dim=-1)
        f = torch.arange(W.shape[-1], device=device, dtype=torch.float32)
        f[0] = 1.0
        n = torch.fft.irfft(W / torch.sqrt(f), n=L, dim=-1)
    elif kind == "impulsive":
        floor = 0.3 * torch.randn(shape, generator=gen, device=device)
        mask = (torch.rand(shape, generator=gen, device=device) < impulse_p).float()
        imp = torch.randn(shape, generator=gen, device=device) * 10.0
        n = floor + mask * imp
    elif kind == "impacts":
        n = _impact_bursts(shape, gen, device)
    elif kind == "harmonic":
        n = _harmonic(shape, gen, device)
    elif kind == "recorded":
        n = _recorded(shape, gen, device)
        n = n - n.mean(-1, keepdim=True)
    else:
        raise ValueError(f"Unknown noise type '{kind}'")
    p = n.pow(2).mean(-1, keepdim=True).clamp_min(1e-12)   # unit power per (b, c)
    return n / p.sqrt()


def _gpower_unit(n: torch.Tensor) -> torch.Tensor:
    """Normalize so 2*exp(EulerGamma)*S0^2=1, independently per window/channel."""
    cg = math.exp(0.5772156649015329)
    s0 = torch.exp(torch.log(n.abs() + 1e-30).mean(dim=-1, keepdim=True))
    return n / (2.0 * cg * s0.square()).sqrt().clamp_min(1e-30)


def add_noise(x: torch.Tensor, snr_db, kind: str = "white", mode: str = "relative",
              ref_power: Optional[torch.Tensor] = None, gen: Optional[torch.Generator] = None,
              convention: str = "power") -> torch.Tensor:
    """x: (B, C, L). snr_db: scalar or (B,) tensor. convention=power|gsnr."""
    B, C, L = x.shape
    x = x.float()
    if not torch.is_tensor(snr_db):
        snr_db = torch.full((B,), float(snr_db))
    snr_db = snr_db.to(x.device, torch.float32).view(B, 1, 1)
    if mode == "relative":
        p_sig = x.pow(2).mean(-1, keepdim=True)
    elif mode == "absolute":
        if ref_power is None:
            raise ValueError("absolute SNR requires ref_power (train clean power per channel)")
        p_sig = ref_power.to(x.device, torch.float32).view(1, C, 1).expand(B, C, 1)
    else:
        raise ValueError(f"Unknown SNR mode '{mode}'")
    if convention not in ("power", "gsnr"):
        raise ValueError(f"Unknown SNR convention {convention!r}; expected power|gsnr")
    if convention == "power":
        sas_match = re.fullmatch(r"sas([0-9.]+)", kind)
        student_match = re.fullmatch(r"student([0-9.]+)", kind)
        if sas_match and float(sas_match.group(1)) < 2.0:
            raise ValueError(f"Infinite-variance noise {kind!r} requires convention='gsnr'")
        if student_match and float(student_match.group(1)) <= 2.0:
            raise ValueError(f"Infinite-variance noise {kind!r} requires convention='gsnr'")
    p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    gdev = gen.device if gen is not None else x.device
    n = _unit_noise((B, C, L), kind, gen, gdev).to(x.device)
    if convention == "gsnr":
        n = _gpower_unit(n)
    return x + n * p_noise.sqrt()


def eval_generator(base_seed: int, snr: float, kind: str, batch_id: int) -> torch.Generator:
    key = f"{base_seed}|{snr:.3f}|{kind}|{batch_id}".encode()
    g = torch.Generator(device="cpu")
    g.manual_seed(zlib.crc32(key))
    return g


class TrainNoiseAugment:
    """On-the-fly training augmentation: random SNR per sample, random type, mode relative/absolute/mixed."""

    def __init__(self, cfg: dict, ref_power: Optional[torch.Tensor]):
        self.enabled = bool(cfg.get("enabled", False))
        self.p = float(cfg.get("prob", 0.8))
        self.snr_range = tuple(cfg.get("snr_range", (-10.0, 10.0)))
        self.types: Sequence[str] = cfg.get("types", ["white"])
        self.mode = cfg.get("mode", "relative")
        self.ref_power = ref_power
        self.convention = str(cfg.get("snr_convention", "power"))   # train.noise_aug.snr_convention only

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        B = x.shape[0]
        lo, hi = self.snr_range
        snr = torch.empty(B, device=x.device).uniform_(lo, hi)
        apply = (torch.rand(B, device=x.device) < self.p).float().view(B, 1, 1)
        kind = self.types[int(torch.randint(len(self.types), (1,)).item())]
        mode = self.mode
        if mode == "mixed":   # half of the batches relative, half absolute SNR
            mode = "relative" if torch.rand(1).item() < 0.5 else "absolute"
        xn = add_noise(x, snr, kind, mode, self.ref_power, convention=self.convention)
        return apply * xn + (1 - apply) * x
