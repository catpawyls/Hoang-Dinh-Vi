"""
PHẦN B — PHÂN NGƯỠNG + HẬU XỬ LÝ (chỉ bạn B sửa file này).

Nhiệm vụ: nhận ảnh xám đã tiền xử lý, trả về mask nhị phân của tuyến tụy.

QUY ƯỚC (bắt buộc):
  - Input : ảnh xám uint8 0..255 (do preprocess trả ra)
  - Output: mask nhị phân, giá trị 0 và 1  (KHÔNG phải 0/255)

Pipeline:
  threshold (global / otsu / adaptive)  ->  Morphology OPENING (xóa đốm nhỏ)

(Đã CHỐT: KHÔNG dùng connected component, KHÔNG chọn vùng lớn nhất —
 để đơn giản và dễ trả lời vấn đáp.)

Tác giả phần B: Hoàng Đình Vị
"""

import numpy as np
import cv2


# ────────────────────────────────────────────────────────────────────────────
# CÁC HÀM PHÂN NGƯỠNG
# ────────────────────────────────────────────────────────────────────────────

def _global_threshold(img: np.ndarray, tol: float = 0.5) -> np.ndarray:
    """
    Phân ngưỡng toàn cục bằng thuật toán lặp (đúng theo slide giảng dạy).

    Thuật toán:
      1. Khởi tạo T = mức xám trung bình của ảnh.
      2. Chia ảnh thành G1 (pixel > T) và G2 (pixel <= T).
      3. Tính μ1 = mean(G1), μ2 = mean(G2).
      4. Cập nhật T_mới = (μ1 + μ2) / 2.
      5. Lặp lại bước 2–4 cho đến khi |T_mới - T_cũ| < tol.

    Tham số:
      img : ảnh xám uint8 (0..255)
      tol : ngưỡng hội tụ, mặc định 0.5 (pixel)

    Trả về:
      mask nhị phân numpy, giá trị 0 hoặc 1
    """
    T = float(img.mean())           # bước 1: T khởi đầu = mức xám TB

    for _ in range(1000):           # giới hạn tối đa 1000 vòng lặp
        G1 = img[img > T]           # bước 2: nhóm sáng
        G2 = img[img <= T]          # bước 2: nhóm tối

        # Tính trung bình từng nhóm (tránh chia 0 khi nhóm rỗng)
        mu1 = float(G1.mean()) if len(G1) > 0 else float(T)
        mu2 = float(G2.mean()) if len(G2) > 0 else float(T)

        T_new = (mu1 + mu2) / 2.0  # bước 4: T mới

        if abs(T_new - T) < tol:   # bước 5: kiểm tra hội tụ
            break
        T = T_new

    mask = (img > T).astype(np.uint8)
    return mask


def _otsu_threshold(img: np.ndarray) -> np.ndarray:
    """
    Phân ngưỡng Otsu — tìm T sao cho phương sai giữa hai lớp lớn nhất.

    Otsu tối ưu ngưỡng T bằng cách duyệt toàn bộ giá trị xám 0..255 và
    chọn T cho phương sai liên lớp (between-class variance) cực đại:
        σ²_B(T) = w1(T)·w2(T)·[μ1(T) - μ2(T)]²

    Lưu ý: Otsu giả định histogram 2 đỉnh (bimodal). Ảnh CT không phải lúc
    nào cũng thoả điều này, nên kết quả có thể kém hơn Global/Adaptive.

    Tham số:
      img : ảnh xám uint8

    Trả về:
      mask nhị phân numpy, giá trị 0 hoặc 1
    """
    # Dùng cv2.threshold với flag THRESH_OTSU (nhanh và chuẩn)
    _, binary = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def _adaptive_threshold(img: np.ndarray,
                        block_size: int = 51,
                        C: int = 5) -> np.ndarray:
    """
    Phân ngưỡng thích nghi (Adaptive Threshold).

    Thay vì một ngưỡng toàn cục, mỗi pixel dùng ngưỡng T riêng được tính
    từ vùng lân cận (block_size × block_size) xung quanh nó:
        T(x,y) = mean_lân_cận(x,y) - C

    Cách này phù hợp với ảnh có độ sáng không đều (ví dụ: vùng tối bên
    cạnh vùng sáng trong cùng một ảnh CT).

    Tham số:
      img        : ảnh xám uint8
      block_size : kích thước vùng lân cận (phải là số lẻ, >= 3)
      C          : hằng số trừ đi từ giá trị TB lân cận

    Trả về:
      mask nhị phân numpy, giá trị 0 hoặc 1
    """
    # cv2 trả ra 0/255; chia 255 để ra 0/1
    binary = cv2.adaptiveThreshold(
        img,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=C
    )
    return (binary // 255).astype(np.uint8)


# ────────────────────────────────────────────────────────────────────────────
# HẬU XỬ LÝ: MORPHOLOGY OPENING
# ────────────────────────────────────────────────────────────────────────────

def _morphology_opening(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Morphology Opening (Erosion → Dilation) để xóa các đốm nhiễu nhỏ.

    Opening = erode rồi dilate:
      - Erode: thu nhỏ vùng sáng, xóa các đốm nhỏ.
      - Dilate: phục hồi kích thước vùng sáng lớn (sau khi đốm nhỏ đã mất).

    Tham số:
      mask        : mask nhị phân {0, 1}
      kernel_size : cạnh của structuring element hình vuông (mặc định 5×5)

    Trả về:
      mask sau opening, vẫn nhị phân {0, 1}
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    # cv2.morphologyEx cần uint8; mask {0,1} ổn vì 1 > 0
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return opened.astype(np.uint8)


# ────────────────────────────────────────────────────────────────────────────
# HÀM CHÍNH: segment()  —  tên/signature KHÔNG được thay đổi
# ────────────────────────────────────────────────────────────────────────────

def segment(img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """
    Phân ngưỡng ảnh xám + hậu xử lý Morphology Opening.

    Tham số:
      img    : ảnh xám uint8 (0..255) do preprocess() của A trả ra
      method : phương pháp phân ngưỡng, một trong:
                 "global"   — Global Threshold lặp (theo slide)
                 "otsu"     — Otsu Threshold (mặc định)
                 "adaptive" — Adaptive Threshold (ngưỡng cục bộ theo lân cận)

    Trả về:
      mask : numpy array cùng kích thước với img, kiểu uint8,
             giá trị CHỈ là 0 (không phải tụy) hoặc 1 (là tụy).
             ⚠️ KHÔNG phải 0/255.
    """
    # ── Bước 1: kiểm tra đầu vào ─────────────────────────────────────────
    if img is None or img.size == 0:
        raise ValueError("segment(): img rỗng hoặc None.")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim != 2:
        raise ValueError("segment(): img phải là ảnh xám 2D (H×W).")

    # ── Bước 2: chọn phương pháp phân ngưỡng ─────────────────────────────
    method = method.lower().strip()

    if method == "global":
        mask = _global_threshold(img)
    elif method == "otsu":
        mask = _otsu_threshold(img)
    elif method == "adaptive":
        mask = _adaptive_threshold(img)
    else:
        raise ValueError(
            f"segment(): method='{method}' không hợp lệ. "
            "Chọn một trong: 'global', 'otsu', 'adaptive'."
        )

    # ── Bước 3: hậu xử lý Morphology Opening ─────────────────────────────
    mask = _morphology_opening(mask, kernel_size=5)

    # ── Bước 4: đảm bảo đầu ra đúng quy ước {0, 1} ───────────────────────
    mask = np.clip(mask, 0, 1).astype(np.uint8)

    return mask
