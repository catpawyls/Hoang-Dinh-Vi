"""
PHẦN B — PHÂN NGƯỠNG + HẬU XỬ LÝ (chỉ bạn B sửa file này).

Nhiệm vụ: nhận ảnh xám đã tiền xử lý (do A trả ra), tạo mask nhị phân
đánh dấu vùng tuyến tụy.

QUY ƯỚC BẮT BUỘC:
  - Input : ảnh xám uint8, giá trị 0..255
  - Output: mask nhị phân, giá trị 0 và 1  ← KHÔNG phải 0/255 !!!

Pipeline:
  threshold (global / otsu / adaptive)  ->  Morphology OPENING (xóa đốm nhỏ)

Đã CHỐT: KHÔNG dùng connected component, KHÔNG chọn vùng lớn nhất.

Tác giả phần B: Hoàng Đình Vị
"""

import numpy as np
import cv2


# ============================================================================
# MÃ GIẢ (Pseudocode) — dùng cho báo cáo mục 3.4 – 3.5
# ============================================================================
#
# ── Global Threshold lặp ────────────────────────────────────────────────────
#   T ← mean(ảnh)
#   Lặp:
#       G1 ← { pixel | pixel > T }
#       G2 ← { pixel | pixel ≤ T }
#       μ1 ← mean(G1) ;  μ2 ← mean(G2)
#       T_mới ← (μ1 + μ2) / 2
#       if |T_mới − T| < 0.5: dừng
#       T ← T_mới
#   Trả về mask: pixel > T → 1, ngược lại → 0
#
# ── Otsu ────────────────────────────────────────────────────────────────────
#   Với mỗi t ∈ [0..255]:
#       w1(t) ← tỉ lệ pixel ≤ t ;  w2(t) ← 1 − w1(t)
#       μ1(t) ← mean pixel ≤ t  ;  μ2(t) ← mean pixel > t
#       σ²_B(t) ← w1(t) · w2(t) · (μ1(t) − μ2(t))²
#   T* ← argmax σ²_B(t)
#   Trả về mask: pixel > T* → 1, ngược lại → 0
#
# ── Adaptive Threshold ──────────────────────────────────────────────────────
#   Với mỗi pixel (x, y):
#       T(x,y) ← mean( lân_cận_kích_thước_B xung_quanh (x,y) ) − C
#       mask(x,y) ← 1 nếu pixel(x,y) > T(x,y), ngược lại 0
#
# ── Morphology Opening ──────────────────────────────────────────────────────
#   mask_eroded ← Erosion(mask, kernel)     # xóa đốm nhỏ
#   mask_out    ← Dilation(mask_eroded, kernel)  # phục hồi vùng lớn
#
# ============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# HÀM CON — PHÂN NGƯỠNG
# ─────────────────────────────────────────────────────────────────────────────

def global_threshold(img: np.ndarray, tol: float = 0.5) -> np.ndarray:
    """
    Phân ngưỡng toàn cục bằng thuật toán lặp (tự hiện thực theo slide).

    Thuật toán:
      Bước 1 — Khởi tạo:  T ← mean(ảnh)
      Bước 2 — Phân nhóm: G1 = {pixel > T},  G2 = {pixel ≤ T}
      Bước 3 — Tính TB:   μ1 = mean(G1),  μ2 = mean(G2)
      Bước 4 — Cập nhật:  T_mới = (μ1 + μ2) / 2
      Bước 5 — Hội tụ:    nếu |T_mới − T| < tol thì dừng, ngược lại quay bước 2

    Đây là thuật toán GIA TĂNG — T hội tụ sau vài chục vòng với ảnh thực.

    Tham số
    -------
    img : np.ndarray
        Ảnh xám uint8 (0–255), nhận từ preprocess().
    tol : float
        Ngưỡng hội tụ, mặc định 0.5 pixel-intensity.

    Trả về
    ------
    mask : np.ndarray
        Mask nhị phân {0, 1}, cùng kích thước với img.
    """
    T = float(img.mean())            # bước 1: ngưỡng ban đầu = mean toàn ảnh

    for iteration in range(1000):    # giới hạn tối đa để tránh vòng vô hạn
        # bước 2: chia hai nhóm
        G1 = img[img > T]            # nhóm sáng (foreground)
        G2 = img[img <= T]           # nhóm tối (background)

        # bước 3: trung bình từng nhóm (phòng nhóm rỗng)
        mu1 = float(G1.mean()) if len(G1) > 0 else T
        mu2 = float(G2.mean()) if len(G2) > 0 else T

        # bước 4: ngưỡng mới
        T_new = (mu1 + mu2) / 2.0

        # bước 5: kiểm tra hội tụ
        if abs(T_new - T) < tol:
            break
        T = T_new

    # áp ngưỡng cuối: pixel > T → 1 (tụy), ngược lại → 0 (nền)
    mask = (img > T).astype(np.uint8)
    return mask


def otsu_threshold(img: np.ndarray) -> np.ndarray:
    """
    Phân ngưỡng Otsu — tìm T* tối đa hoá phương sai liên lớp.

    Công thức phương sai liên lớp (between-class variance):
        σ²_B(T) = w1(T) · w2(T) · [μ1(T) − μ2(T)]²

    Ở đây dùng cv2 (đã hiện thực đầy đủ, hiệu quả cao).

    ⚠  Lưu ý cho vấn đáp:
       Otsu giả định histogram ảnh có 2 đỉnh rõ (bimodal). Ảnh CT thường
       có phân phối phức tạp hơn — Otsu vẫn dùng được nhưng có thể chọn T
       không tối ưu trong một số lát cắt CT.

    Tham số
    -------
    img : np.ndarray  — ảnh xám uint8

    Trả về
    ------
    mask : np.ndarray  — mask nhị phân {0, 1}
    """
    # THRESH_OTSU yêu cầu src uint8; trả về thresh, dst (0/255)
    _, binary = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def adaptive_threshold(img: np.ndarray,
                       block_size: int = 51,
                       C: int = 5) -> np.ndarray:
    """
    Phân ngưỡng thích nghi — mỗi pixel dùng ngưỡng T(x,y) riêng.

    Công thức:
        T(x,y) = mean( lân_cận block_size×block_size quanh (x,y) ) − C

    Ưu điểm so với ngưỡng toàn cục: xử lý tốt khi độ sáng không đều
    (ví dụ: vùng tối và sáng nằm kề nhau trong cùng một lát cắt CT).

    Tham số
    -------
    img        : np.ndarray  — ảnh xám uint8
    block_size : int         — kích thước lân cận (số lẻ, ≥ 3), mặc định 51
    C          : int         — hằng số trừ đi từ TB lân cận, mặc định 5

    Trả về
    ------
    mask : np.ndarray  — mask nhị phân {0, 1}
    """
    # cv2.adaptiveThreshold trả 0/255 → chia 255 để ra 0/1
    binary = cv2.adaptiveThreshold(
        src=img,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=C,
    )
    return (binary // 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# HÀM CON — HẬU XỬ LÝ: MORPHOLOGY OPENING
# ─────────────────────────────────────────────────────────────────────────────

def opening(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Morphology Opening = Erosion rồi Dilation.

    Tác dụng:
      - Erosion  → thu nhỏ tất cả vùng sáng, xóa đốm nhiễu nhỏ hơn kernel.
      - Dilation → phục hồi vùng sáng lớn (những vùng còn sót sau erode).

    Kết quả: mask sạch hơn, bớt nhiễu điểm ảnh lẻ, không làm ảnh hưởng
    nhiều đến hình dạng vùng tuyến tụy thực sự.

    Tham số
    -------
    mask        : np.ndarray  — mask nhị phân {0, 1}
    kernel_size : int         — cạnh của structuring element vuông (mặc định 5)

    Trả về
    ------
    mask_opened : np.ndarray  — mask {0, 1} sau opening
    """
    # Structuring element hình vuông kernel_size × kernel_size
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    # MORPH_OPEN = erode rồi dilate một lần
    mask_opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask_opened.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# HÀM CHÍNH: segment()  ←  TÊN VÀ SIGNATURE KHÔNG ĐƯỢC THAY ĐỔI
# ─────────────────────────────────────────────────────────────────────────────

def segment(img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """
    Phân ngưỡng ảnh xám + hậu xử lý Morphology Opening → mask nhị phân.

    Đây là hàm duy nhất được gọi từ bên ngoài (main.py).
    Tên hàm, kiểu tham số, kiểu trả về KHÔNG được sửa.

    Tham số
    -------
    img : np.ndarray
        Ảnh xám uint8 (0–255). Nhận từ preprocess() của thành viên A.

    method : str, mặc định "otsu"
        Phương pháp phân ngưỡng:
          "global"   → Global Threshold lặp (tự hiện thực theo slide)
          "otsu"     → Otsu Threshold (thư viện cv2)
          "adaptive" → Adaptive Threshold (thư viện cv2)

    Trả về
    ------
    mask : np.ndarray
        Mảng numpy cùng kích thước với img, dtype=uint8.
        Giá trị CHỈ là:
          0 — không phải vùng tuyến tụy
          1 — vùng tuyến tụy
        ⚠️ KHÔNG phải 0/255.
    """
    # ── Kiểm tra đầu vào ────────────────────────────────────────────────────
    if img is None or img.size == 0:
        raise ValueError("[segment] img rỗng hoặc None.")
    if img.ndim != 2:
        raise ValueError(f"[segment] Cần ảnh xám 2D, nhận được shape={img.shape}.")
    if img.dtype != np.uint8:
        # tự ép kiểu thay vì báo lỗi — tránh crash khi A trả float
        img = np.clip(img, 0, 255).astype(np.uint8)

    # ── Bước 1: Phân ngưỡng ─────────────────────────────────────────────────
    method = method.lower().strip()

    if method == "global":
        mask = global_threshold(img)
    elif method == "otsu":
        mask = otsu_threshold(img)
    elif method == "adaptive":
        mask = adaptive_threshold(img)
    else:
        raise ValueError(
            f"[segment] method='{method}' không hợp lệ. "
            "Chọn một trong: 'global', 'otsu', 'adaptive'."
        )

    # ── Bước 2: Hậu xử lý Morphology Opening ────────────────────────────────
    mask = opening(mask, kernel_size=5)

    # ── Đảm bảo đầu ra đúng quy ước {0, 1} ──────────────────────────────────
    mask = np.clip(mask, 0, 1).astype(np.uint8)

    return mask


# ─────────────────────────────────────────────────────────────────────────────
# TỰ KIỂM TRA — chạy: python segment.py
# (mục 7 trong TASK_B_segment.md)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # ── Tạo ảnh giả: nền tối 100×100, ô vuông sáng 30×30 ở giữa ────────────
    img_test = np.zeros((100, 100), dtype=np.uint8)
    img_test[35:65, 35:65] = 200          # ô sáng → giả lập vùng tuyến tụy
    ground_truth = np.zeros((100, 100), dtype=np.uint8)
    ground_truth[35:65, 35:65] = 1        # ground truth tương ứng

    def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
        """Dice = 2·|A∩B| / (|A| + |B|)"""
        intersection = int((pred * gt).sum())
        total = int(pred.sum()) + int(gt.sum())
        return (2 * intersection / total) if total > 0 else 1.0

    print("=" * 60)
    print("TỰ KIỂM TRA segment.py — ảnh giả 100×100, ô sáng 30×30")
    print("=" * 60)

    all_pass = True
    for m in ["global", "otsu", "adaptive"]:
        mask_out = segment(img_test, method=m)

        # Kiểm tra quy ước đầu ra
        unique_vals = np.unique(mask_out)
        values_ok   = set(unique_vals).issubset({0, 1})
        shape_ok    = mask_out.shape == img_test.shape
        dtype_ok    = mask_out.dtype == np.uint8
        dice        = dice_score(mask_out, ground_truth)
        dice_ok     = dice > 0.80          # ngưỡng chấp nhận tối thiểu

        status = "✅ PASS" if (values_ok and shape_ok and dtype_ok and dice_ok) else "❌ FAIL"
        if not (values_ok and shape_ok and dtype_ok and dice_ok):
            all_pass = False

        print(f"\n  method = '{m}'  {status}")
        print(f"    giá trị trong mask : {unique_vals.tolist()}"
              f"  {'OK' if values_ok else '← LỖI: phải là [0, 1]'}")
        print(f"    shape              : {mask_out.shape}"
              f"  {'OK' if shape_ok else '← LỖI: sai kích thước'}")
        print(f"    dtype              : {mask_out.dtype}"
              f"  {'OK' if dtype_ok else '← LỖI: phải là uint8'}")
        print(f"    số pixel = 1       : {int(mask_out.sum())}"
              f"  (kỳ vọng ≈ 900 cho ô 30×30)")
        print(f"    Dice với GT        : {dice:.4f}"
              f"  {'OK' if dice_ok else '← THẤP: kiểm tra lại thuật toán'}")

    print("\n" + "=" * 60)
    if all_pass:
        print("KẾT QUẢ: TẤT CẢ PASS — segment.py sẵn sàng nộp ✅")
    else:
        print("KẾT QUẢ: CÓ LỖI — xem chi tiết bên trên ❌")
        sys.exit(1)
    print("=" * 60)
