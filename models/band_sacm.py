# -*- coding: utf-8 -*-
"""
[v9] SACM theo dải tần + M̂ điều khiển trong/ngoài vùng phản xạ.

Sửa 2 điểm yếu đo được ở v8.4:
  (1) Một α chung cho mọi tần số -> trừ lẹm vùng không phản xạ (psnr_none -0.95 dB) và mép
      phản xạ (Real20/Postcard -0.5 dB). => tách dải bằng Haar, mỗi dải có α_b và g_b riêng.
  (2) M̂ chỉ là 1 kênh gợi ý trong prior -> có thể bị bỏ qua. => M̂ chọn head trong/ngoài:
          A = M̂·A_trong + (1 − M̂)·A_ngoài     (cho α, g và dlogit)

Khối dùng cho upy2 (levels=1: 2 dải LL1 | H1) và upy3, upy4 (levels=2: 3 dải LL2 | H2 | H1):
  - Haar trực giao, khả nghịch chính xác, không tham số.
  - Thân SACM chung ở kích thước dải thô nhất, thấy CẢ các dải (dải H1 lấy trung bình 2x2).
  - levels=2: head riêng cho H1 ở đúng độ phân giải H1 (nhận h phóng x2 + H1 của F_I, F_R).
  - D_b = g_b · (F_I,b − α_b · F_R,b) ;  F_diff = IDWT(D)
  - dlogit (miền không gian) cộng vào logit mask_e của MASK_GENE gốc.
Mọi head khởi tạo 0 -> α_b = 1, g_b = 1, dlogit = 0 -> F_diff = F_I − F_R: trùng RAGNet / v8.4 ở bước 0.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt(x):
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2


def haar_idwt(ll, lh, hl, hh):
    B, C, h, w = ll.shape
    out = ll.new_empty(B, C, h * 2, w * 2)
    out[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
    out[..., 0::2, 1::2] = (ll + lh - hl - hh) / 2
    out[..., 1::2, 0::2] = (ll - lh + hl - hh) / 2
    out[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return out


def _groups(c, g=16):
    g = min(g, c)
    while c % g:
        g -= 1
    return g


def _zero(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


def mix(a_in, a_out, m):
    """M̂ chọn head: trong vùng phản xạ dùng a_in, ngoài dùng a_out. m=None -> chỉ a_in."""
    return a_in if m is None else m * a_in + (1.0 - m) * a_out


class BandSACM(nn.Module):
    is_band = True
    GATE_C0 = 3.0          # [v12]: logit khởi tạo của cổng sạch

    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, ch, prior_ch=5, levels=2, mid=None, gate=True, h1_mid=32, use_s=False, clean_gate=False,
    # [CODE CŨ GIỮ LẠI BẰNG #]:              band_dc=False, mgate=False):
    # [CODE CŨ GIỮ LẠI BẰNG #]: def __init__(self, ch, prior_ch=5, levels=2, mid=None, gate=True, h1_mid=32, use_s=False, clean_gate=False,
    # [CODE CŨ GIỮ LẠI BẰNG #]:              band_dc=False, mgate=False, sub_mode='mul'):   # [THÊM MỚI - ablation SACM]
    def __init__(self, ch, prior_ch=5, levels=2, mid=None, gate=True, h1_mid=32, use_s=False, clean_gate=False,
                 band_dc=False, mgate=False, sub_mode='mul', save_ctx=False):   # [THÊM MỚI - band_rag]
        super(BandSACM, self).__init__()
        self.save_ctx = bool(save_ctx)     # [THÊM MỚI - band_rag]
        self._last_ctx = None              # [THÊM MỚI - band_rag]
        self.sub_mode = sub_mode   # [THÊM MỚI - ablation SACM]: 'mul' (chuẩn) | 'add' (F_I - (F_R + beta))
        if self.sub_mode == 'add':
            self.register_buffer('sub_add_on', torch.ones(1))
        # [v9gM]: mọi độ lệch khỏi RAGNet nhân với M̂ ở đúng độ phân giải của dải:
        #   α = 1 + M̂·(α_học − 1), g = 1 + M̂·(g_học − 1), dlogit = M̂·dlogit_học
        #   -> vùng M̂ ≈ 0 (sạch) y hệt RAGNet (F_I − F_R, mask gốc); chỉ vùng phản xạ mới được chỉnh.
        self.mgate = bool(mgate)
        if self.mgate:
            self.register_buffer('mg_on', torch.ones(1))
        # [v9gD]: giữ thành phần DC của dải thấp nhất bằng đúng phép trừ gốc RAGNet:
        #   D_LL <- D_LL − mean_hw(D_LL) + mean_hw(F_I,LL − F_R,LL)   (từng ảnh, từng kênh)
        #   α, g chỉ còn PHÂN BỐ LẠI theo vị trí, không dời được mức trung bình (độ sáng chung) của cảnh.
        #   Không tham số; buffer dc_on chỉ để nhận cấu hình từ checkpoint.
        self.band_dc = bool(band_dc)
        if self.band_dc:
            self.register_buffer('dc_on', torch.ones(1))
        assert levels in (1, 2)
        self.ch, self.levels, self.gate = ch, levels, gate
        mid = mid or min(ch // 2, 64)
        self.nb = 2                                   # số dải ở kích thước thô: (thấp, giữa) hoặc (thấp, cao)
        per_feat = ch * (1 + 3 + (3 if levels == 2 else 0))
        self.compress = nn.Sequential(
            nn.Conv2d(3 * per_feat + prior_ch, mid, 1, bias=False),
            nn.GroupNorm(_groups(mid), mid), nn.ReLU(inplace=True))
        # [v11]: S là kênh prior thứ 5 (chỉ số 4 trong r); cột trọng số của S khởi tạo 0 -> khớp v9 ở bước 0
        self.use_s = use_s
        if use_s:
            with torch.no_grad():
                self.compress[0].weight[:, 3 * per_feat + 4].zero_()
        self.dw_d1 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.dw_d3 = nn.Conv2d(mid, mid, 3, padding=3, dilation=3, groups=mid)
        self.relu = nn.ReLU(inplace=True)
        self.k = 4 if gate else 2                     # (α_in, α_out[, g_in, g_out]) cho mỗi dải
        self.head_coarse = _zero(nn.Conv2d(mid, ch * self.nb * self.k, 1))
        self.head_mask = _zero(nn.Conv2d(mid, ch * 2, 1))          # dlogit_in, dlogit_out
        if use_s:   # [v11]: số hạng theo độ đậm  logit += S̃·A_S  (α, g mỗi dải; dlogit), khởi tạo 0
            self.ks = 2 if gate else 1
            self.head_S = _zero(nn.Conv2d(mid, ch * self.nb * self.ks, 1))
            self.head_S_mask = _zero(nn.Conv2d(mid, ch, 1))
        if levels == 2:
            self.h1_refine = nn.Sequential(
                nn.Conv2d(mid + 6 * ch, h1_mid, 1, bias=False),
                nn.GroupNorm(_groups(h1_mid, 8), h1_mid), nn.ReLU(inplace=True),
                nn.Conv2d(h1_mid, h1_mid, 3, padding=1), nn.ReLU(inplace=True))
            self.head_h1 = _zero(nn.Conv2d(h1_mid, ch * self.k, 1))
            if use_s:
                self.head_S_h1 = _zero(nn.Conv2d(h1_mid, ch * self.ks, 1))
        # [v12]: CỔNG SẠCH theo dải: D_b = g_b·(F_I,b − z_b·α_b·F_R,b),
        #   z_b = sigmoid(c_b + a_b·S̃ + w_b·M̂) · (1 + e^{-C0})  (theo từng kênh)
        #   c_b = C0, a_b = w_b = 0 lúc khởi tạo -> z_b = 1 đúng bằng v11b ở bước 0.
        #   Vùng sạch (S̃, M̂ thấp): z -> 0 = TẮT hẳn phép trừ (α ∈ [0.5, 1.5] không làm được).
        self.clean_gate = clean_gate
        if clean_gate:
            n_sites = 3 if levels == 2 else 2          # (dải thấp, dải giữa/cao[, dải H1])
            p0 = torch.zeros(n_sites, 3, ch)
            p0[:, 0] = self.GATE_C0
            self.gate_p = nn.Parameter(p0)
        self.stats_names = ('alpha', 'dlogit')

    def _ag(self, t, m, ts=None, s=None):
        """t: (B, k*C, ...) -> α, g theo trong/ngoài. [v11]: ts (B, ks*C), s = S̃ -> cộng s·ts vào logit."""
        parts = torch.split(t, self.ch, dim=1)
        la = mix(parts[0], parts[1], m)
        lg = mix(parts[2], parts[3], m) if self.gate else None
        if ts is not None and s is not None:
            q = torch.split(ts, self.ch, dim=1)
            la = la + s * q[0]
            if self.gate:
                lg = lg + s * q[1]
        # [CODE CŨ GIỮ LẠI BẰNG #]: alpha = 1.0 + 0.5 * torch.tanh(la)
        # [CODE CŨ GIỮ LẠI BẰNG #]: g = 2.0 * torch.sigmoid(lg) if self.gate else None
        # [CODE CŨ GIỮ LẠI BẰNG #]: if getattr(self, 'mgate', False) and m is not None:      # [v9gM]
        # [CODE CŨ GIỮ LẠI BẰNG #]:     alpha = 1.0 + m * (alpha - 1.0)
        # [CODE CŨ GIỮ LẠI BẰNG #]:     g = 1.0 + m * (g - 1.0) if g is not None else None
        # [THÊM MỚI - ablation SACM]: sub_mode='add' -> beta_raw = 0.5*tanh(la) (khởi tạo 0), nhân RMS(F_I) ở _sub
        if getattr(self, 'sub_mode', 'mul') == 'add':
            alpha = 0.5 * torch.tanh(la)
        else:
            alpha = 1.0 + 0.5 * torch.tanh(la)
        g = 2.0 * torch.sigmoid(lg) if self.gate else None
        if getattr(self, 'mgate', False) and m is not None:      # [v9gM]
            alpha = (m * alpha) if getattr(self, 'sub_mode', 'mul') == 'add' else (1.0 + m * (alpha - 1.0))   # [THÊM MỚI - ablation SACM]
            g = 1.0 + m * (g - 1.0) if g is not None else None
        return alpha, g

    def _gate(self, site, s, m):
        """[v12]: z (B, C, h, w) của cổng sạch ở vị trí site; s = S̃, m = M̂ (cùng kích thước, có thể None)."""
        if not self.clean_gate:
            return None
        c, a, w = [t.view(1, -1, 1, 1) for t in self.gate_p[site]]
        u = c
        if s is not None:
            u = u + a * s
        if m is not None:
            u = u + w * m
        return torch.sigmoid(u) * (1.0 + math.exp(-self.GATE_C0))

    def _dc(self, low, i_ll, r_ll):
        """[v9gD]: ép mean_hw của dải thấp về mean_hw(F_I − F_R). Ghi lại độ dời DC (trước khi ép) để log."""
        if not self.band_dc:
            return low
        m_new = low.mean(dim=(2, 3), keepdim=True)
        m_base = (i_ll - r_ll).mean(dim=(2, 3), keepdim=True)
        if self.training:
            with torch.no_grad():
                self.stats_dc = ((m_new - m_base).abs().mean() / m_base.abs().mean().clamp_min(1e-6)).item()
        return low - m_new + m_base

    # [CODE CŨ GIỮ LẠI BẰNG #]: @staticmethod
    # [CODE CŨ GIỮ LẠI BẰNG #]: def _sub(i_b, r_b, alpha, g, z=None):
    # [CODE CŨ GIỮ LẠI BẰNG #]:     a = alpha if z is None else z * alpha            # [v12]: z·α -> có thể về 0 (không trừ)
    # [CODE CŨ GIỮ LẠI BẰNG #]:     d = i_b - a * r_b
    # [CODE CŨ GIỮ LẠI BẰNG #]:     return d if g is None else g * d
    def _sub(self, i_b, r_b, alpha, g, z=None):   # [THÊM MỚI - ablation SACM]
        if getattr(self, 'sub_mode', 'mul') == 'add':
            rms = (i_b.float().pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6).sqrt().to(i_b.dtype)
            beta = alpha * rms
            if z is not None:
                beta = z * beta
            d = i_b - (r_b + beta)
        else:
            a = alpha if z is None else z * alpha            # [v12]: z·α -> có thể về 0 (không trừ)
            d = i_b - a * r_b
        return d if g is None else g * d

    def forward(self, f_i, f_r, f_dec, r, m=None, s=None, m_low=None):
        H, W = f_i.shape[-2:]
        k = 2 ** self.levels
        ph, pw = (-H) % k, (-W) % k
        if ph or pw:
            pad = (0, pw, 0, ph)
            f_i, f_r, f_dec, r = [F.pad(t, pad, mode='replicate') for t in (f_i, f_r, f_dec, r)]
            m = F.pad(m, pad, mode='replicate') if m is not None else None
            s = F.pad(s, pad, mode='replicate') if s is not None else None
            m_low = F.pad(m_low, pad, mode='replicate') if m_low is not None else None
        I1, R1, D1 = haar_dwt(f_i), haar_dwt(f_r), haar_dwt(f_dec)
        if self.levels == 2:
            I2, R2, D2 = haar_dwt(I1[0]), haar_dwt(R1[0]), haar_dwt(D1[0])
            S = I2[0].shape[-2:]
            feats = []
            for b2, b1 in ((I2, I1), (R2, R1), (D2, D1)):
                feats += [b2[0], *b2[1:], *[F.avg_pool2d(t, 2) for t in b1[1:]]]
        else:
            S = I1[0].shape[-2:]
            feats = [t for b in (I1, R1, D1) for t in b]
        rS = torch.cat([F.adaptive_avg_pool2d(r[:, :-1], S), F.adaptive_max_pool2d(r[:, -1:], S)], 1)
        z = self.compress(torch.cat(feats + [rS], 1))
        h = self.relu(self.dw_d1(z) + self.dw_d3(z))
        mS = F.adaptive_avg_pool2d(m, S) if m is not None else None
        # [v9gB]: dải thấp (LL) trộn theo Ŝ (độ mạnh); dải cao (H) theo L̂ (cấu trúc); mask theo max
        mL = F.adaptive_avg_pool2d(m_low, S) if m_low is not None else mS
        mM = torch.maximum(mS, mL) if (m_low is not None and mS is not None) else mS
        use_s = self.use_s and s is not None             # [v11]
        sS = F.adaptive_avg_pool2d(s, S) if use_s else None
        cs = torch.split(self.head_S(h), self.ch * self.ks, dim=1) if use_s else (None, None)

        co = torch.split(self.head_coarse(h), self.ch * self.k, dim=1)
        a_low, g_low = self._ag(co[0], mL, cs[0], sS)
        a_b2, g_b2 = self._ag(co[1], mS, cs[1], sS)      # dải giữa (levels=2) hoặc dải cao (levels=1)
        sG = (sS if use_s else None)
        if self.clean_gate and sG is None and s is not None:   # S̃ vẫn dùng cho cổng khi có
            sG = F.adaptive_avg_pool2d(s, S)
        z_low, z_b2 = self._gate(0, sG, mS), self._gate(1, sG, mS)   # [v12]
        if self.levels == 2:
            low = self._dc(self._sub(I2[0], R2[0], a_low, g_low, z_low), I2[0], R2[0])   # [v9gD]
            midb = [self._sub(i, rr, a_b2, g_b2, z_b2) for i, rr in zip(I2[1:], R2[1:])]
            S1 = I1[1].shape[-2:]
            hu = F.interpolate(h, size=S1, mode='bilinear', align_corners=False)
            t = self.h1_refine(torch.cat([hu, *I1[1:], *R1[1:]], 1))
            m1 = F.adaptive_avg_pool2d(m, S1) if m is not None else None
            s1 = F.adaptive_avg_pool2d(s, S1) if use_s else None
            a_h1, g_h1 = self._ag(self.head_h1(t), m1, self.head_S_h1(t) if use_s else None, s1)
            s1G = s1 if use_s else (F.adaptive_avg_pool2d(s, S1) if (self.clean_gate and s is not None) else None)
            z_h1 = self._gate(2, s1G, m1)                                  # [v12]
            highb = [self._sub(i, rr, a_h1, g_h1, z_h1) for i, rr in zip(I1[1:], R1[1:])]
            out = haar_idwt(haar_idwt(low, *midb), *highb)
            alphas = (a_low, a_b2, a_h1); gates = (g_low, g_b2, g_h1)
            zs, ms = (z_low, z_b2, z_h1), (mS, mS, m1)
        else:
            low = self._dc(self._sub(I1[0], R1[0], a_low, g_low, z_low), I1[0], R1[0])   # [v9gD]
            highb = [self._sub(i, rr, a_b2, g_b2, z_b2) for i, rr in zip(I1[1:], R1[1:])]
            out = haar_idwt(low, *highb)
            alphas = (a_low, a_b2); gates = (g_low, g_b2)
            zs, ms = (z_low, z_b2), (mS, mS)

        mk = torch.split(self.head_mask(h), self.ch, dim=1)
        dl = mix(mk[0], mk[1], mM)
        if self.mgate and mM is not None:                        # [v9gM]: mask chỉ được chỉnh ở vùng phản xạ
            dl = mM * dl
        if use_s:
            dl = dl + sS * self.head_S_mask(h)
        dlogit = F.interpolate(dl, size=out.shape[-2:], mode='bilinear', align_corners=False)
        out, dlogit = out[..., :H, :W], dlogit[..., :H, :W]
        if getattr(self, '_capture', False):   # [chẩn đoán C6]: chỉ bật từ script dump_maps.py
            with torch.no_grad():
                base = (f_i - f_r)[..., :H, :W]
                self.cap = dict(alphas=[a.mean(1, keepdim=True).cpu() for a in alphas],
                                gates=[(g.mean(1, keepdim=True).cpu() if g is not None else None) for g in gates],
                                dlogit=dlogit.mean(1, keepdim=True).cpu(),
                                dF=(out - base).abs().mean(1, keepdim=True).cpu(),
                                dF_signed=(out - base).mean(1, keepdim=True).cpu(),
                                base_abs=base.abs().mean(1, keepdim=True).cpu())
        if self.training:
            with torch.no_grad():
                self.stats = (min(a.min().item() for a in alphas), sum(a.mean().item() for a in alphas) / len(alphas),
                              dlogit.min().item(), dlogit.mean().item())
                self.stats_band = tuple((a.mean().item(), (g.mean().item() if g is not None else 1.0)) for a, g in zip(alphas, gates))
                if self.clean_gate:   # [v12]: z trung bình ở vùng sạch (M̂ < 0.5) / vùng phản xạ (M̂ >= 0.5) theo dải
                    def _zm(z, mm, inside):
                        if mm is None:
                            return z.mean().item() if inside else float('nan')
                        sel = (mm >= 0.5) if inside else (mm < 0.5)
                        sel = sel.expand_as(z)
                        return z[sel].mean().item() if sel.any() else float('nan')
                    self.stats_gate = tuple((_zm(z, mm, False), _zm(z, mm, True)) for z, mm in zip(zs, ms))
                    self.stats_gate_c = tuple(self.gate_p[i, 0].mean().item() for i in range(len(zs)))
        if self.save_ctx:   # [THÊM MỚI - band_rag]: lưu ngữ cảnh cho BandRAGBranch (mặt nạ / PConv theo dải)
            self._last_ctx = (h, (t if self.levels == 2 else None), mS, (m1 if self.levels == 2 else None))
        return out, dlogit


class BandRAGBranch(nn.Module):
    """
    [THÊM MỚI - band_rag]: Mở rộng phân dải Haar sang mặt nạ RAG (Hướng B: use_pconv=False),
    Partial Conv bù trừ theo dải (Hướng A: use_pconv=True), và bản Hướng C (mask_hpconv:
    safe_mask nhân m_base khóa rò rỉ vùng phản xạ mạnh + high_pconv_only chỉ chạy
    Partial Conv cho dải trung/cao H2, H1).
    Khởi tạo bằng 0 -> bước 0 trả phần dư (0, 0), trùng khớp tuyệt đối pretrain / BandSACM.
    """
    def __init__(self, ch, levels=2, mid=None, h1_mid=32, use_pconv=False, high_pconv_only=False, safe_mask=False,
                 use_strong_refine=False):
        super(BandRAGBranch, self).__init__()
        assert levels in (1, 2)
        self.ch = ch
        self.levels = levels
        self.use_pconv = bool(use_pconv)
        self.high_pconv_only = bool(high_pconv_only)
        self.safe_mask = bool(safe_mask)
        mid = mid or min(ch // 2, 64)
        c2 = 2 * ch
        self.head_bmask_coarse = _zero(nn.Conv2d(mid, c2 * 4, 1))
        if levels == 2:
            self.head_bmask_h1 = _zero(nn.Conv2d(h1_mid, c2 * 2, 1))
        if self.use_pconv:
            self.pool3 = nn.AvgPool2d(3, stride=1, padding=1)
            if not self.high_pconv_only:
                self.pconv_low = self._make_pconv(c2)
            self.pconv_b2 = self._make_pconv(c2)
            if levels == 2:
                self.pconv_h1 = self._make_pconv(c2)
        self.strong_refine = None
        if use_strong_refine:
            hidden = min(32, c2)
            # Giữ chuỗi RNG của các lớp cũ khi so cùng seed với band_mask.
            with torch.random.fork_rng(devices=[]):
                self.strong_refine = nn.Sequential(
                    nn.Conv2d(c2, hidden, 1),
                    nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                    nn.GELU(),
                    _zero(nn.Conv2d(hidden, c2, 1)),
                )

    @staticmethod
    def _make_pconv(c2):
        # Không đặt ReLU bên trong để giữ trọn dấu âm/dương của dải cao tần trước IDWT
        return nn.Sequential(
            nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),
            _zero(nn.Conv2d(c2, c2, 1)),
        )

    def forward(self, x, mask, ctx):
        h, t, mS, m1 = ctx
        H, W = x.shape[-2:]
        k = 2 ** self.levels
        ph, pw = (-H) % k, (-W) % k
        if ph or pw:
            pad = (0, pw, 0, ph)
            x_pad = F.pad(x, pad, mode='replicate')
            mask_pad = F.pad(mask, pad, mode='replicate')
        else:
            x_pad, mask_pad = x, mask

        X1 = haar_dwt(x_pad)
        if self.levels == 2:
            X2 = haar_dwt(X1[0])

        c2 = 2 * self.ch
        in_low, out_low, in_b2, out_b2 = torch.split(self.head_bmask_coarse(h), c2, dim=1)
        mS_base = F.adaptive_avg_pool2d(mask_pad, h.shape[-2:]) if (self.safe_mask or self.use_pconv) else None
        m1_base = F.adaptive_avg_pool2d(mask_pad, t.shape[-2:]) if (self.levels == 2 and (self.safe_mask or self.use_pconv)) else None

        if self.safe_mask:
            # [Hướng C]: nhân m_base để khóa rò rỉ vùng phản xạ nặng (mask_e -> 0), vẫn giữ quyền chỉnh gain ở LL
            dm_low = 0.5 * torch.tanh(mix(in_low, out_low, mS)) * mS_base
            dm_b2 = 0.5 * torch.tanh(mix(in_b2, out_b2, mS)) * mS_base
        else:
            dm_low = torch.tanh(mix(in_low, out_low, mS))
            dm_b2 = torch.tanh(mix(in_b2, out_b2, mS))

        if self.levels == 2:
            in_h1, out_h1 = torch.split(self.head_bmask_h1(t), c2, dim=1)
            if self.safe_mask:
                dm_h1 = 0.5 * torch.tanh(mix(in_h1, out_h1, m1)) * m1_base
            else:
                dm_h1 = torch.tanh(mix(in_h1, out_h1, m1))
            dx = haar_idwt(
                haar_idwt(dm_low * X2[0], *[dm_b2 * xb for xb in X2[1:]]),
                *[dm_h1 * xb for xb in X1[1:]],
            )[..., :H, :W]
        else:
            dx = haar_idwt(dm_low * X1[0], *[dm_b2 * xb for xb in X1[1:]])[..., :H, :W]

        if not self.use_pconv:
            return dx, None

        m_b2 = torch.clamp(mS_base + dm_b2, 0.0, 1.0)
        den_b2 = self.pool3(m_b2).mean(dim=1, keepdim=True) + 1e-6

        x_low_src = X2[0] if self.levels == 2 else X1[0]
        x_b2_src = X2[1:] if self.levels == 2 else X1[1:]
        if self.high_pconv_only:
            y_low = torch.zeros_like(x_low_src)
        else:
            m_low = torch.clamp(mS_base + dm_low, 0.0, 1.0)
            den_low = self.pool3(m_low).mean(dim=1, keepdim=True) + 1e-6
            y_low = self.pconv_low(x_low_src * m_low) / den_low
        y_b2 = [self.pconv_b2(xb * m_b2) / den_b2 for xb in x_b2_src]

        if self.levels == 2:
            m_h1 = torch.clamp(m1_base + dm_h1, 0.0, 1.0)
            den_h1 = self.pool3(m_h1).mean(dim=1, keepdim=True) + 1e-6
            y_h1 = [self.pconv_h1(xb * m_h1) / den_h1 for xb in X1[1:]]
            dy = haar_idwt(haar_idwt(y_low, *y_b2), *y_h1)[..., :H, :W]
        else:
            dy = haar_idwt(y_low, *y_b2)[..., :H, :W]
        return dx, dy


def parse_band_cfg(cfg):
    """'3320' = số dải cho (upy4, upy3, upy2, upy1). 3 -> Haar 2 tầng, 2 -> 1 tầng, 0 -> không chia.
    Trả về số tầng Haar theo thứ tự (upy1, upy2, upy3, upy4)."""
    cfg = str(cfg)
    assert len(cfg) == 4 and set(cfg) <= {'0', '2', '3'}, f'band_cfg không hợp lệ: {cfg}'
    lv = {'0': 0, '2': 1, '3': 2}
    return [lv[c] for c in cfg[::-1]]


def detect_v9(state_T):
    """Đọc cấu hình v9 từ GT_state: (v9, band_cfg, band_gate)."""
    # [THÊM MỚI - ablation SACM]: tự nhận diện chế độ sub_mode / mask_mode từ checkpoint
    sub_mode = 'add' if (state_T is not None and any('.sacm.sub_add_on' in k for k in state_T)) else 'mul'
    mask_mode = 'add'
    if state_T is not None:
        for _k, _v in state_T.items():
            if _k.endswith('.mask_mul_on'):
                mask_mode = 'mul2' if float(_v.item()) > 1.5 else 'mul'
                break
    # [THÊM MỚI - band_rag]: nhận diện Hướng B (mask) / Hướng A (mask_pconv) / Hướng C (mask_hpconv) từ checkpoint
    if state_T is not None and any('.band_rag.strong_refine.' in k for k in state_T):
        band_rag_mode = 'mask_residual'
    elif state_T is not None and any('.band_rag.pconv_low.' in k for k in state_T):
        band_rag_mode = 'mask_pconv'
    elif state_T is not None and any('.band_rag.pconv_b2.' in k for k in state_T):
        band_rag_mode = 'mask_hpconv'
    elif state_T is not None and any('.band_rag.' in k for k in state_T):
        band_rag_mode = 'mask'
    else:
        band_rag_mode = 'none'
    if state_T is None or not any('sacm.head_coarse' in k or 'sacm.head_alpha_out' in k for k in state_T):
        # [CODE CŨ GIỮ LẠI BẰNG #]: return dict(v9=False)
        # [CODE CŨ GIỮ LẠI BẰNG #]: return dict(v9=False, sacm_sub_mode=sub_mode, sacm_mask_mode=mask_mode)   # [THÊM MỚI - ablation SACM]
        return dict(v9=False, sacm_sub_mode=sub_mode, sacm_mask_mode=mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
    digits, gate = [], True
    for nm in ('upy4', 'upy3', 'upy2', 'upy1'):
        if f'{nm}.sacm.head_coarse.weight' in state_T:
            two = f'{nm}.sacm.h1_refine.0.weight' in state_T
            digits.append('3' if two else '2')
            w = state_T[f'{nm}.sacm.head_coarse.weight']
            ch = state_T[f'{nm}.sacm.head_mask.weight'].shape[0] // 2
            gate = (w.shape[0] // (ch * 2)) == 4
        else:
            digits.append('0')
    clean = any('.sacm.gate_p' in k for k in state_T)     # [v12]
    dc = any('.sacm.dc_on' in k for k in state_T)          # [v9gD]
    mg = any('.sacm.mg_on' in k for k in state_T)          # [v9gM]
    # [CODE CŨ GIỮ LẠI BẰNG #]: return dict(v9=True, band_cfg=''.join(digits), band_gate=gate, clean_gate=clean, band_dc=dc, mgate=mg)
    # [CODE CŨ GIỮ LẠI BẰNG #]: return dict(v9=True, band_cfg=''.join(digits), band_gate=gate, clean_gate=clean, band_dc=dc, mgate=mg, sacm_sub_mode=sub_mode, sacm_mask_mode=mask_mode)   # [THÊM MỚI - ablation SACM]
    return dict(v9=True, band_cfg=''.join(digits), band_gate=gate, clean_gate=clean, band_dc=dc, mgate=mg, sacm_sub_mode=sub_mode, sacm_mask_mode=mask_mode, band_rag_mode=band_rag_mode)   # [THÊM MỚI - band_rag]
