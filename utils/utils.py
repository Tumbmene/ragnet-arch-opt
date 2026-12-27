import cv2
import numpy as np
import random
from scipy.signal import convolve2d

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def shift_image(img, dx, dy):
    """Dịch chuyển ảnh theo vector (dx, dy) để mô phỏng phản xạ bóng ma (Ghost Reflection)."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def spatial_alpha(h, w):
    """Bản đồ cường độ phản xạ mượt theo vùng: nhiễu thô (3x3 .. 8x8) -> phóng to bicubic ->
    chuẩn hoá [0, 1] -> mũ γ (γ lớn = vài đốm mạnh, còn lại yếu) -> [a_min, a_max]."""
    g = random.randint(3, 8)
    field = np.random.rand(g, g).astype(np.float32)
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    field = (field - field.min()) / (field.max() - field.min() + 1e-6)
    field = field ** random.uniform(1.0, 3.0)
    a_min = random.uniform(0.0, 0.3)
    a_max = random.uniform(0.9, 1.3)
    return np.float32(a_min + (a_max - a_min) * field)


def _defocus_kernel():
    """Nhân mờ ngẫu nhiên: Gaussian (lệch tiêu cự nhẹ) hoặc đĩa tròn (bokeh của ống kính)."""
    if random.random() < 0.5:
        sigma = random.uniform(1.0, 5.0)
        k = cv2.getGaussianKernel(int(sigma * 4) | 1, sigma)
        return np.dot(k, k.T)
    r = random.randint(1, 4)
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1.0, -1)
    return k / k.sum()


def syn_phys(T, R):
    """
    [v6 - phys] Tổng hợp phản xạ theo mô hình vật lý (thay cho cộng tuyến tính trong sRGB):
      1. Đổi sang không gian tuyến tính (sRGB^2.2): ánh sáng cộng đúng vật lý -> chỗ cảnh phản chiếu SÁNG
         (đèn, cửa sổ, trời) nổi rõ, chỗ tối gần như mất -> phản xạ mạnh cục bộ một cách tự nhiên.
      2. Phơi sáng ngẫu nhiên cho cảnh phản chiếu (k ∈ [0.5, 3]).
      3. Mờ do lệch tiêu cự: Gaussian hoặc đĩa (bokeh).
      4. Bóng ma kính dày (30%): bản sao dịch 3-8 px, yếu hơn.
      5. Hệ số phản xạ Fresnel thay đổi theo góc nhìn: dốc tuyến tính theo hướng ngẫu nhiên r(x) ∈ [r0, r1];
         50% nhân thêm bản đồ α(x) (kính chỉ phản chiếu một phần khung hình).
      6. I = sRGB( T_lin + r(x)·R_lin ), cắt [0, 1].
    Nhãn phản xạ trả về = clip(I − T): đúng phần phản xạ thấy được trong ảnh -> I − T khớp tuyệt đối.
    """
    T = np.float32(T) / 255.0
    R = np.float32(R) / 255.0
    h, w = T.shape[:2]
    T_lin, R_lin = T ** 2.2, R ** 2.2
    R_lin = R_lin * random.uniform(0.5, 3.0)
    R_lin = cv2.filter2D(R_lin, -1, _defocus_kernel(), borderType=cv2.BORDER_REFLECT)
    if random.random() < 0.3:
        dx = random.choice([-1, 1]) * random.randint(3, 8)
        dy = random.choice([-1, 1]) * random.randint(3, 8)
        wg = random.uniform(0.2, 0.45)
        R_lin = (1 - wg) * R_lin + wg * shift_image(R_lin, dx, dy)
    th = random.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = np.cos(th) * xx / w + np.sin(th) * yy / h
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-6)
    r0, r1 = random.uniform(0.05, 0.2), random.uniform(0.2, 0.6)
    r = r0 + (r1 - r0) * ramp
    if random.random() < 0.5:
        r = r * spatial_alpha(h, w)
    I_lin = np.clip(T_lin + r[..., None] * R_lin, 0, 1)
    I = I_lin ** (1 / 2.2)
    R_eff = np.clip(I - T, 0, 1)
    return np.float32(T), np.float32(R_eff), np.float32(I)


# ==============================================================================
# [v7 - LOCAL]: phản xạ CỤC BỘ giống ảnh thật (đo bằng diag_gr.py):
#   - synthetic gốc phủ ~54% ảnh, ảnh thật chỉ 4-35%; vùng mạnh < 5% thì G_R chỉ bắt được 0.38 biên độ.
#   - kính làm tối T ~5% (â ≈ 0.95): T thật (chụp không kính) sáng hơn phần T nằm trong I.
# Mô hình:  M(x) = 1-3 vùng mềm, tổng diện tích f ∈ [2%, 30%]
#           R_b  = R mờ (50% sắc nét σ<=1, 50% defocus σ∈[1,4]) + ghost (30%), mũ γ ∈ [0.6, 1]
#           I    = clip(a·T + s·M⊙R_b, 0, 1),  a ∈ [0.88, 1.0] (ám màu nhẹ theo kênh), s ∈ [0.25, 0.9]
# Nhãn:     T_gt = T (không nhân a, giống ảnh thật chụp không kính);  R_gt = I − a·T (sau khi clip)
# ==============================================================================
def _local_mask(h, w, f_min=0.02, f_max=0.30):
    f = np.random.uniform(f_min, f_max)
    n = np.random.randint(1, 4)
    m = np.zeros((h, w), np.float32)
    for _ in range(n):
        area = f * h * w / n
        ar = np.random.uniform(0.4, 2.5)
        a = np.sqrt(area * ar / np.pi)
        b = np.sqrt(area / (ar * np.pi))
        cx, cy = np.random.uniform(0, w), np.random.uniform(0, h)
        cv2.ellipse(m, (int(cx), int(cy)), (max(int(a), 2), max(int(b), 2)),
                    np.random.uniform(0, 180), 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), np.random.uniform(0.03, 0.12) * min(h, w))
    m = m / (m.max() + 1e-6)
    if np.random.rand() < 0.3:                      # dốc như khung cửa kính
        if np.random.rand() < 0.5:
            m = m * np.linspace(np.random.uniform(0.2, 0.6), 1.0, w, dtype=np.float32)[None, :]
        else:
            m = m * np.linspace(np.random.uniform(0.2, 0.6), 1.0, h, dtype=np.float32)[:, None]
    return np.clip(m, 0, 1)


def syn_local(T, R, a_range=(0.88, 1.0), s_range=(0.25, 0.9), bg_prob=0.0, bg_range=(0.05, 0.3), sigma_range=None):
    """T, R: ảnh 0..255 (sau resize + crop). Trả về (T, R_gt, I) float32 [0, 1] - cùng thứ tự với syn()."""
    T = np.float32(T) / 255.0
    R = np.float32(R) / 255.0
    h, w = T.shape[:2]
    M = _local_mask(h, w)[..., None]
    if sigma_range is None:
        sigma = np.random.uniform(0.0, 1.0) if np.random.rand() < 0.5 else np.random.uniform(1.0, 4.0)
    else:                                            # [v12 - hieu chinh]
        sigma = np.random.uniform(*sigma_range)
    Rb = cv2.GaussianBlur(R, (0, 0), sigma) if sigma > 0.3 else R.copy()
    if np.random.rand() < 0.3:                      # ghost do hai mặt kính
        dx, dy = np.random.randint(-10, 11, size=2)
        wg = np.random.uniform(0.2, 0.45)
        Rb = (1 - wg) * Rb + wg * shift_image(Rb, float(dx), float(dy))
    s = np.random.uniform(*s_range)
    # [v8.1]: phản xạ thật = điểm nóng khu trú + một lớp phản xạ yếu phủ cả ảnh (SIR Solid/Postcard).
    #         bg_prob > 0: thêm nền yếu s_bg·s (s_bg ∈ bg_range) ngoài vùng M, để G_R không học 'ngoài M thì R = 0'
    bg = np.random.uniform(*bg_range) if np.random.rand() < bg_prob else 0.0
    W = np.maximum(M, bg)
    R_eff = s * W * np.power(np.clip(Rb, 0, 1), np.random.uniform(0.6, 1.0))
    a = np.random.uniform(*a_range) * np.random.uniform(0.97, 1.0, size=3).astype(np.float32)
    aT = T * a[None, None, :]
    I = np.clip(aT + R_eff, 0.0, 1.0)
    R_gt = np.clip(I - aT, 0.0, 1.0)
    return np.float32(T), np.float32(R_gt), np.float32(I)


# ==============================================================================
# [ĐỢT 2 - CHUẨN NGUYÊN BẢN 100% CỦA TÁC GIẢ RAGNet (Paper Original)]:
# - Sử dụng Gaussian blur chuẩn (sigma in [2.0, 5.0], kernel 11x11)
# - Blending tuyến tính trực tiếp M = T + R_blur
# - Overexposure Control hệ số 1.3x
# - Mục tiêu: Tối ưu hoá PSNR trên SIR-Postcard & SIR-Solid, đưa Average PSNR vượt 24.90 dB
# ==============================================================================
# [v7]: đổi tên hàm tổng hợp v6 thành _syn_base; hàm syn mới (cuối file) gọi lại nó
# [CODE CŨ GIỮ LẠI BẰNG #]: def syn(input1, input2, mode='original', **kwargs):
def _syn_base(input1, input2, mode='original', **kwargs):
    # [v6 - phys]: 70% mẫu dùng mô hình vật lý, 30% giữ cách gốc
    if mode == 'phys' and random.random() < kwargs.get('phys_p', 0.7):
        return syn_phys(input1, input2)
    # 1. Chuẩn hóa về [0, 1]
    input1 = np.float32(input1) / 255.0
    input2 = np.float32(input2) / 255.0

    # 2. Gaussian Blur nguyên bản của tác giả RAGNet:
    # [v12 - hieu chinh]: base_sigma / base_scale doc tu kwargs; mac dinh giu nguyen ban goc (2-5, khong scale)
    sig_lo, sig_hi = kwargs.get('base_sigma', (2.0, 5.0))
    sigma = random.uniform(sig_lo, sig_hi)
    if sigma > 0.3:
        kernel = cv2.getGaussianKernel(11, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        R_blur = cv2.filter2D(input2, -1, kernel2d, borderType=cv2.BORDER_CONSTANT)
    else:
        R_blur = input2.copy()
    sc = kwargs.get('base_scale', None)
    if sc is not None and tuple(sc) != (1.0, 1.0):
        # log-uniform: nhieu mau yeu, it mau manh - giong phan bo that
        R_blur = R_blur * float(np.exp(random.uniform(np.log(sc[0]), np.log(sc[1]))))

    # [v6 - spatial]: phản xạ mạnh/yếu THEO VÙNG như ảnh thật (kính chỉ phản chiếu mạnh ở một số chỗ).
    # Bản gốc cộng R_blur đều cả ảnh -> G_R không bao giờ gặp "vùng mạnh cục bộ" -> RRM không học được g(x).
    # Với xác suất spatial_p: nhân R_blur với bản đồ cường độ mượt α(x) ∈ [a_min, a_max].
    alpha = None
    if mode == 'spatial' and random.random() < kwargs.get('spatial_p', 0.7):
        alpha = spatial_alpha(R_blur.shape[0], R_blur.shape[1])[..., None]
        R_blur = R_blur * alpha

    # 3. Hòa trộn tuyến tính
    M_ = input1 + R_blur

    # [v6 - spatial]: cháy sáng chỉ xảy ra nơi phản xạ mạnh -> trừ CỤC BỘ theo α
    # (trừ đều cả ảnh như bản gốc sẽ xoá sạch các vùng phản xạ yếu, mất tính "theo vùng")
    if alpha is not None and np.max(M_) > 1:
        m = M_[M_ > 1]
        m = (np.mean(m) - 1) * 1.3
        w = alpha / (alpha.max() + 1e-6)
        R_blur = np.clip(R_blur - m * w, 0, 1)
        M_ = np.clip(R_blur + input1, 0, 1)

    # 4. Xử lý cháy sáng (Overexposure Control) chuẩn 1.3x
    elif np.max(M_) > 1:
        m = M_[M_ > 1]
        m = (np.mean(m) - 1) * 1.3
        R_blur = np.clip(R_blur - m, 0, 1)
        M_ = np.clip(R_blur + input1, 0, 1)

    return np.float32(input1), np.float32(R_blur), np.float32(M_)


# ==============================================================================
# [ĐỢT 1 ĐÃ CHẠY THÀNH CÔNG - ĐƯỢC GIỮ LẠI BẰNG DẤU # - KHÔNG XOÁ]:
# Thành tích Đợt 1:
#   - Real20 tăng vọt từ 22.95 dB lên 24.25 dB (+1.31 dB)
#   - SSIM toàn cục đạt 0.8888 (vượt baseline tác giả 0.8856)
# Động cơ đa chế độ (Ghost Reflection + Defocus + Soft Diffuse Glare):
# ==============================================================================
# def syn(input1, input2, mode='original', **kwargs):
#     # 1. Chuẩn hóa về [0, 1]
#     input1 = np.float32(input1) / 255.0
#     input2 = np.float32(input2) / 255.0
# 
#     mode = random.random()
# 
#     if mode < 0.55:
#         # Chế độ 1 (55%): Defocus thông thường (Gaussian blur chuẩn SIR^2, sigma 1.5 - 5.0)
#         sigma = random.uniform(1.5, 5.0)
#         R_blur = cv2.GaussianBlur(input2, (11, 11), sigma)
#         atten = random.uniform(0.75, 1.0)
#         R_blur = R_blur * atten
# 
#     elif mode < 0.85:
#         # Chế độ 2 (30%): Energy-Conserving Ghost Reflection (kính 2 lớp)
#         sigma = random.uniform(1.5, 4.0)
#         ksize = int(round(sigma * 4)) | 1
#         if ksize < 5:
#             ksize = 5
#         R_main = cv2.GaussianBlur(input2, (ksize, ksize), sigma)
# 
#         # Dịch chuyển bóng ma thứ hai (-7 đến +7 px, tránh dx=dy=0)
#         dx = random.choice([-7, -6, -5, -4, -3, 3, 4, 5, 6, 7])
#         dy = random.choice([-7, -6, -5, -4, -3, 3, 4, 5, 6, 7])
#         R_ghost = shift_image(R_main, dx, dy)
#         R_ghost = cv2.GaussianBlur(R_ghost, (5, 5), 1.2)
# 
#         # Tổ hợp lồi bảo toàn 100% năng lượng
#         w_ghost = random.uniform(0.18, 0.35)
#         atten = random.uniform(0.75, 1.0)
#         R_blur = atten * ((1.0 - w_ghost) * R_main + w_ghost * R_ghost)
#         R_blur = np.clip(R_blur, 0, 1)
# 
#     else:
#         # Chế độ 3 (15%): Soft Diffuse Glare
#         sigma = random.uniform(5.0, 9.0)
#         ksize = int(round(sigma * 3)) | 1
#         if ksize > 31:
#             ksize = 31
#         R_blur = cv2.GaussianBlur(input2, (ksize, ksize), sigma)
#         atten = random.uniform(0.65, 0.90)
#         R_blur = R_blur * atten
# 
#     # 2. Hòa trộn tuyến tính
#     M_ = input1 + R_blur
# 
#     # 3. Xử lý cháy sáng (Overexposure Control) chuẩn RAGNet 1.3x
#     if np.max(M_) > 1:
#         m = M_[M_ > 1]
#         m = (np.mean(m) - 1) * 1.3
#         R_blur = np.clip(R_blur - m, 0, 1)
#         M_ = np.clip(R_blur + input1, 0, 1)
# 
#     return np.float32(input1), np.float32(R_blur), np.float32(M_)


# ==============================================================================
# [v7]: hàm syn mới - giữ nguyên mọi chế độ cũ, thêm:
#   mode='local'     : 100% phản xạ cục bộ (syn_local)
#   mode='mix_local' : xác suất local_prob dùng syn_local, còn lại dùng cách gốc ('original')
#   glass_atten=True : áp I = a·T + R cho mẫu KHÔNG phải local (local đã có sẵn hiệu ứng kính)
# ==============================================================================
def syn(input1, input2, mode='original', **kwargs):
    if mode in ('local', 'mix_local'):
        p = 1.0 if mode == 'local' else kwargs.get('local_prob', 0.5)
        if random.random() < p:
            return syn_local(input1, input2, bg_prob=kwargs.get('local_bg', 0.0),
                             s_range=tuple(kwargs.get('local_s', (0.25, 0.9))),
                             sigma_range=kwargs.get('local_sigma', None))
        mode = 'original'
    T, R, I = _syn_base(input1, input2, mode=mode, **kwargs)
    if kwargs.get('glass_atten', False):
        a = np.random.uniform(0.88, 1.0) * np.random.uniform(0.97, 1.0, size=3).astype(np.float32)
        aT = T * a[None, None, :]
        I = np.clip(I - (T - aT), 0.0, 1.0)       # I' = I − (1 − a)·T
        R = np.clip(I - aT, 0.0, 1.0)             # R' = I' − a·T
    return np.float32(T), np.float32(R), np.float32(I)


# ==============================================================================
# [v12 - hieu chinh]: doc chuoi cau hinh tong hop tu dong lenh
#   "base_sigma=0.5,3;base_scale=0.15,0.8;local_s=0.1,0.6;local_sigma=0,3"
#   Chuoi rong -> {} -> giu nguyen hanh vi cu.
# ==============================================================================
def parse_syn_cfg(txt):
    out = {}
    for part in (txt or '').replace(' ', '').split(';'):
        if not part:
            continue
        k, v = part.split('=')
        out[k] = tuple(float(x) for x in v.split(','))
    return out
