"""Các hàm mất mát tương phản và cơ chế lựa chọn mẫu âm thích nghi.

Ký hiệu: z là embedding đã chuẩn hóa của 2N góc nhìn, s_ij = z_i . z_j, tau là nhiệt độ.
    L_i = -log  exp(s_i+/tau) / ( exp(s_i+/tau) + sum_j w_ij exp(s_ij/tau) )
SimCLR đặt w_ij = 1. ANS-CL (đề xuất) tính w_ij từ ba yếu tố, không dùng nhãn:
    w_ij  ∝  keep_ij * hard_ij * rare_j
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossConfig:
    method: str = "ans"        # simclr | hcl | ans
    tau: float = 0.2           # nhiệt độ
    # HCL (Robinson và cộng sự, 2021)
    hcl_beta: float = 1.0
    hcl_tau_plus: float = 0.1
    # ANS-CL, chọn trên các seed phát triển 100-102, không dùng tập test
    beta: float = 1.0          # mức ưu tiên mẫu âm khó
    gamma: float = 1.0         # mức giảm ảnh hưởng của mẫu thuộc vùng đông
    fn_scale: float = 1.5      # hệ số nhân tỉ lệ âm giả ước lượng
    fn_power: float = 1.0      # vùng đông hơn trung bình lọc mạnh hơn, vùng thưa lọc nhẹ hơn
    fn_soft: float = 0.05      # độ mềm của ngưỡng lọc âm giả
    memory_negatives: int = 1024  # số mẫu âm lấy thêm từ bộ nhớ (0 = chỉ dùng trong lô)
    use_filter: bool = True
    use_hard: bool = True
    use_rare: bool = True
    warmup: float = 0.15       # tỉ lệ số epoch đầu dùng w = 1
    ramp: float = 0.15         # tỉ lệ số epoch tăng dần lên w thích nghi


def pair_masks(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """pos[i] = chỉ số góc nhìn còn lại của ảnh i; neg_mask loại bản thân và cặp dương."""
    idx = torch.arange(2 * n)
    pos = (idx + n) % (2 * n)
    neg = torch.ones(2 * n, 2 * n, dtype=torch.bool)
    neg[idx, idx] = False
    neg[idx, pos] = False
    return pos, neg


@torch.no_grad()
def adaptive_weights(sim: torch.Tensor, neg_mask: torch.Tensor, rho_anchor: torch.Tensor,
                     rho_neg: torch.Tensor, cfg: LossConfig) -> dict[str, torch.Tensor]:
    """Tính trọng số mẫu âm.

    rho là mật độ cục bộ: tỉ lệ mẫu trong bộ nhớ được coi là cùng nhóm ngữ nghĩa.
      keep: với mỗi neo i, phần q_i = fn_scale * rho_i * (rho_i / rho_tb)^fn_power mẫu âm
            giống nhất bị coi là âm giả và giảm trọng số. Neo ở vùng đông lọc nhiều,
            neo ở vùng thưa lọc rất ít.
      hard: trong số còn lại, mẫu âm càng giống neo càng được chú ý.
      rare: mẫu âm đến từ vùng thưa được tăng trọng số để lớp đuôi không bị lấn át.
    """
    n_neg = neg_mask.sum(1, keepdim=True).clamp(min=1)
    ones = torch.ones_like(sim)
    keep, hard, rare = ones, ones, ones
    if cfg.use_filter:
        ranked = sim.masked_fill(~neg_mask, -2.0).sort(dim=1, descending=True).values
        relative = (rho_anchor / rho_neg.mean()) ** cfg.fn_power
        frac = (cfg.fn_scale * rho_anchor * relative).clamp(max=0.5)
        rank = (frac.view(-1, 1) * n_neg).long()
        threshold = ranked.gather(1, torch.minimum(rank, n_neg - 1))
        keep = torch.sigmoid((threshold - sim) / cfg.fn_soft)
    if cfg.use_hard:
        hard = torch.exp(cfg.beta * sim / cfg.tau)
    if cfg.use_rare:
        rare = (rho_neg.view(1, -1) ** -cfg.gamma).expand_as(sim)
    weight = keep * hard * rare * neg_mask
    weight = weight * n_neg / weight.sum(1, keepdim=True).clamp(min=1e-12)
    return {"keep": keep, "hard": hard, "rare": rare, "weight": weight}


def hcl_loss(sim: torch.Tensor, pos: torch.Tensor, neg_mask: torch.Tensor,
             cfg: LossConfig) -> torch.Tensor:
    """Hard negative loss theo công thức gốc của Robinson và cộng sự (2021)."""
    p = torch.exp(sim.gather(1, pos.view(-1, 1)).squeeze(1) / cfg.tau)
    n_neg = int(neg_mask[0].sum())
    neg = torch.exp(sim / cfg.tau) * neg_mask
    imp = torch.exp(cfg.hcl_beta * sim / cfg.tau) * neg_mask
    reweighted = (imp * neg).sum(1) / (imp.sum(1) / n_neg)
    ng = (-cfg.hcl_tau_plus * n_neg * p + reweighted) / (1 - cfg.hcl_tau_plus)
    ng = ng.clamp(min=n_neg * torch.e ** (-1 / cfg.tau))
    return -torch.log(p / (p + ng)).mean()


def weighted_info_nce(sim: torch.Tensor, pos: torch.Tensor, neg_mask: torch.Tensor,
                      tau: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    logits = sim / tau
    if weight is not None:
        logits = logits + torch.log(weight.clamp(min=1e-12))
    neg = torch.logsumexp(logits.masked_fill(~neg_mask, -1e9), dim=1)
    p = sim.gather(1, pos.view(-1, 1)).squeeze(1) / tau
    return (torch.logaddexp(p, neg) - p).mean()


def ramp_lambda(progress: float, cfg: LossConfig) -> float:
    """0 trong giai đoạn khởi động, tăng tuyến tính đến 1."""
    if cfg.ramp <= 0:
        return float(progress >= cfg.warmup)
    return float(min(1.0, max(0.0, (progress - cfg.warmup) / cfg.ramp)))


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, cfg: LossConfig,
                     rho: torch.Tensor | None = None, progress: float = 1.0,
                     extra: tuple | None = None) -> torch.Tensor:
    """progress thuộc [0,1]: tiến độ huấn luyện, điều khiển lịch khởi động.

    extra = (z_mem, rho_mem, valid): mẫu âm lấy từ bộ nhớ, valid[i, m] = False khi mẫu m
    chính là ảnh i. Tổng trọng số luôn bằng 2N - 2 như SimCLR, nên thêm mẫu âm không làm
    thay đổi tương quan độ lớn giữa cặp dương và phần âm.
    """
    z = torch.cat([z1, z2])
    sim = z @ z.T
    pos, neg_mask = pair_masks(len(z1))
    if cfg.method == "hcl":
        return hcl_loss(sim, pos, neg_mask, cfg)
    weight = None
    if cfg.method == "ans" and rho is not None:
        lam = ramp_lambda(progress, cfg)
        if lam > 0:
            n_batch, r = len(z), rho.repeat(2)
            weight = (1 - lam) * neg_mask
            rho_neg = r
            if extra is not None:
                z_mem, rho_mem, valid = extra
                sim = torch.cat([sim, z @ z_mem.T], 1)
                neg_mask = torch.cat([neg_mask, valid.repeat(2, 1)], 1)
                weight = torch.cat([weight, torch.zeros(n_batch, len(z_mem))], 1)
                rho_neg = torch.cat([r, rho_mem])
            w = adaptive_weights(sim.detach(), neg_mask, r, rho_neg, cfg)["weight"]
            weight = weight + lam * w * (n_batch - 2) / neg_mask.sum(1, keepdim=True)
    return weighted_info_nce(sim, pos, neg_mask, cfg.tau, weight)


class DensityMemory:
    """Bộ nhớ embedding của toàn tập huấn luyện, dùng để ước lượng mật độ rho không cần nhãn."""

    def __init__(self, size: int, dim: int, kappa: float = 0.75, soft: float = 0.05,
                 momentum: float = 0.5):
        self.bank = torch.zeros(size, dim)
        self.filled = torch.zeros(size, dtype=torch.bool)
        self.kappa, self.soft, self.momentum = kappa, soft, momentum
        self.rho = torch.full((size,), 0.1)
        self.pos_sim = 0.8     # trung bình trượt độ giống nhau của cặp dương

    @torch.no_grad()
    def update(self, idx: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor) -> None:
        mean = F.normalize(z1 + z2, dim=1)
        m = torch.where(self.filled[idx], self.momentum, 0.0).unsqueeze(1)
        self.bank[idx] = F.normalize(m * self.bank[idx] + (1 - m) * mean, dim=1)
        self.filled[idx] = True
        self.pos_sim = 0.95 * self.pos_sim + 0.05 * float((z1 * z2).sum(1).mean())

    @property
    def threshold(self) -> float:
        """Hai mẫu coi là cùng nhóm khi độ giống nhau vượt kappa lần độ giống của cặp dương."""
        return self.kappa * self.pos_sim

    @torch.no_grad()
    def density(self, z: torch.Tensor) -> torch.Tensor:
        bank = self.bank[self.filled]
        if len(bank) == 0:
            return torch.full((len(z),), 0.1)
        near = torch.sigmoid((z @ bank.T - self.threshold) / self.soft).mean(1)
        return near.clamp(1.0 / len(bank), 0.5)

    @torch.no_grad()
    def refresh(self) -> None:
        """Tính lại mật độ cho mọi mẫu trong bộ nhớ, gọi một lần mỗi epoch."""
        for part in torch.arange(len(self.bank)).split(1024):
            self.rho[part] = self.density(self.bank[part])

    def sample(self, idx: torch.Tensor, count: int) -> tuple:
        """Lấy ngẫu nhiên count mẫu âm từ bộ nhớ cho lô gồm các ảnh idx.

        Trả về (vị trí đã lấy, (embedding, mật độ, mặt nạ hợp lệ)).
        """
        pool = self.filled.nonzero().flatten()
        if count <= 0 or len(pool) == 0:
            return None, None
        pick = pool[torch.randperm(len(pool))[:count]]
        return pick, (self.bank[pick], self.rho[pick], idx.view(-1, 1) != pick.view(1, -1))
