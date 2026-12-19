# -*- coding: utf-8 -*-
"""影像色彩、自訂卷積與頻域/水印置亂整合平台 (Streamlit 版)

功能：亮度/對比、RGB、YUV、HSV 遮罩、卷積濾波器(含自訂 3x3~7x7)、
      8x8 DCT 頻域轉換、Arnold 圖像置亂。
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from scipy.fft import dctn, idctn

# ---------------------------------------------------------------------------
# 預設卷積核心
# ---------------------------------------------------------------------------
PRESET_KERNELS = {
    "原圖 (Identity)": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
    "平均模糊 (Normalized Box Blur)": np.ones((3, 3), dtype=np.float32) / 9.0,
    "高斯模糊 (Gaussian Blur)": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0,
    "邊緣偵測 (Edge Detection)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    "邊緣強化 / 銳化 (Sharpen)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "浮雕效果 (Emboss)": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
}
CUSTOM_NAME = "自訂核心 (Custom Matrix)"
ASSETS_DIR = Path(__file__).parent / "assets"


# ---------------------------------------------------------------------------
# Arnold 變換
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def find_period(N: int, k: int) -> int:
    T_k = np.array([[1, 1], [k, k + 1]], dtype=np.int64)
    I = np.eye(2, dtype=np.int64)
    curr = T_k % N
    alpha = 1
    while not np.array_equal(curr, I):
        curr = (curr @ T_k) % N
        alpha += 1
        if alpha > N * N * 6:
            return N * 3
    return alpha


def matrix_power_mod(M: np.ndarray, power: int, mod: int) -> np.ndarray:
    result = np.eye(2, dtype=np.int64)
    base = M % mod
    while power > 0:
        if power % 2 == 1:
            result = (result @ base) % mod
        base = (base @ base) % mod
        power //= 2
    return result


def arnold_transform(image: np.ndarray, k: int, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return image
    N = image.shape[0]
    T_k = np.array([[1, 1], [k, k + 1]], dtype=np.int64)
    T_power = matrix_power_mod(T_k, iterations, N)

    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    coords = np.stack([x.ravel(), y.ravel()])
    new_coords = (T_power @ coords) % N
    x_new, y_new = new_coords[0], new_coords[1]

    transformed = np.zeros_like(image)
    transformed[x_new, y_new] = image[x.ravel(), y.ravel()]
    return transformed


# ---------------------------------------------------------------------------
# 8x8 區塊 DCT (向量化，與逐區塊迴圈結果相同但快很多)
# ---------------------------------------------------------------------------
def block_dct(gray: np.ndarray):
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    cropped = gray[:h8, :w8].astype(np.float32)
    blocks = cropped.reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
    coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
    recon = idctn(coeffs, axes=(2, 3), norm="ortho")
    to_img = lambda b: b.transpose(0, 2, 1, 3).reshape(h8, w8)
    return cropped, to_img(coeffs), to_img(recon)


# ---------------------------------------------------------------------------
# 主處理流程
# ---------------------------------------------------------------------------
def process_image(input_img, p):
    """input_img: RGB uint8 ndarray, p: 參數 dict。
    回傳 (左圖, 中圖或 None, 右圖, 模式字串)。"""
    img = input_img.astype(np.float32)

    # 第一階段：色彩調整
    img[:, :, 0] *= p["r"] / 100.0
    img[:, :, 1] *= p["g"] / 100.0
    img[:, :, 2] *= p["b"] / 100.0
    img = np.clip(img, 0, 255)
    img = np.clip(img * (p["contrast"] / 100.0) + p["brightness"], 0, 255).astype(np.uint8)

    yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV).astype(np.float32)
    yuv[:, :, 0] *= p["y"] / 100.0
    yuv[:, :, 1] *= p["u"] / 100.0
    yuv[:, :, 2] *= p["v"] / 100.0
    yuv = np.clip(yuv, 0, 255).astype(np.uint8)
    adjusted = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)

    # 第二階段：卷積
    kernel = p["custom_kernel"] if p["preset"] == CUSTOM_NAME else PRESET_KERNELS[p["preset"]]
    out = np.clip(cv2.filter2D(adjusted, -1, kernel), 0, 255).astype(np.uint8)

    # 第三階段：HSV 遮罩
    if p["enable_mask"]:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
        lower = np.array([p["h_min"], p["s_min"], p["v_min"]])
        upper = np.array([p["h_max"], p["s_max"], p["v_max"]])
        mask = cv2.inRange(hsv, lower, upper)
        out = cv2.bitwise_and(out, out, mask=mask)

    # 第四階段：DCT
    if p["enable_dct"]:
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        if min(gray.shape) < 8:
            raise ValueError("圖片太小，至少需要 8x8 像素才能做 DCT。")
        cropped, coeffs, recon = block_dct(gray)
        pre = cv2.cvtColor(cropped.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        log_dct = np.log(np.abs(coeffs) + 1)
        mid = cv2.cvtColor(
            cv2.normalize(log_dct, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLOR_GRAY2RGB,
        )
        post = cv2.cvtColor(np.clip(recon, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        return pre, mid, post, "dct"

    # 第五階段：Arnold
    if p["enable_arnold"]:
        h, w, _ = out.shape
        n = min(h, w)
        square = out[:n, :n]
        alpha = find_period(n, p["arnold_k"])
        scrambled = np.zeros_like(square)
        for ch in range(3):
            scrambled[:, :, ch] = arnold_transform(square[:, :, ch], p["arnold_k"], p["arnold_r"])
        restored = np.zeros_like(scrambled)
        reverse_steps = (alpha - p["arnold_r"]) % alpha
        for ch in range(3):
            restored[:, :, ch] = arnold_transform(scrambled[:, :, ch], p["arnold_k"], reverse_steps)
        return square.copy(), scrambled, restored, "arnold"

    return input_img, None, out, "normal"


# ---------------------------------------------------------------------------
# 介面
# ---------------------------------------------------------------------------
def load_image(source, max_side):
    pil = Image.open(source).convert("RGB")
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side))
    return np.array(pil)


def find_sample():
    if ASSETS_DIR.exists():
        for f in sorted(ASSETS_DIR.iterdir()):
            if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                return f
    return None


def main():
    st.set_page_config(page_title="影像濾鏡工具箱", page_icon="🎨", layout="wide")
    st.title("🎨 影像色彩、自訂卷積與頻域/水印置亂整合平台")

    with st.sidebar:
        st.header("輸入")
        uploaded = st.file_uploader("上傳圖片", type=["png", "jpg", "jpeg", "bmp", "webp"])
        max_side = st.slider("圖片最大邊長 (超過會縮小，加快處理)", 128, 1600, 512, 32)

    source = uploaded or find_sample()
    if source is None:
        st.info("請先在左側上傳一張圖片。")
        return
    if not uploaded:
        st.caption("目前使用 assets/ 內的範例圖，可在左側上傳自己的圖片。")
    input_img = load_image(source, max_side)

    # ---- 參數區 ----
    st.subheader("參數控制與設定")
    t_bc, t_rgb, t_yuv, t_hsv, t_ker, t_dct, t_arn = st.tabs(
        ["亮度與對比", "RGB 通道", "YUV 色彩空間", "HSV 遮罩", "卷積濾波器", "DCT 頻域", "Arnold 置亂"]
    )
    p = {}
    with t_bc:
        p["brightness"] = st.slider("亮度 (Brightness)", -100, 100, 0, 1)
        p["contrast"] = st.slider("對比 (Contrast %)", 0, 200, 100, 5)
    with t_rgb:
        p["r"] = st.slider("Red 通道強度 (%)", 0, 200, 100, 5)
        p["g"] = st.slider("Green 通道強度 (%)", 0, 200, 100, 5)
        p["b"] = st.slider("Blue 通道強度 (%)", 0, 200, 100, 5)
    with t_yuv:
        p["y"] = st.slider("Y (亮度 %)", 0, 200, 100, 5)
        p["u"] = st.slider("U (色度 U %)", 0, 200, 100, 5)
        p["v"] = st.slider("V (色度 V %)", 0, 200, 100, 5)
    with t_hsv:
        p["enable_mask"] = st.checkbox("啟用 HSV 遮罩", value=False)
        p["h_min"], p["h_max"] = st.slider("H 範圍 (Hue)", 0, 180, (0, 180), 1)
        p["s_min"], p["s_max"] = st.slider("S 範圍 (Saturation)", 0, 255, (0, 255), 1)
        p["v_min"], p["v_max"] = st.slider("V 範圍 (Value)", 0, 255, (0, 255), 1)
    with t_ker:
        p["preset"] = st.selectbox(
            "選擇卷積濾波器 (Kernel Preset)", list(PRESET_KERNELS.keys()) + [CUSTOM_NAME]
        )
        p["custom_kernel"] = None
        if p["preset"] == CUSTOM_NAME:
            size = int(st.selectbox("自訂核心大小", ["3x3", "5x5", "7x7"])[0])
            st.markdown("#### 🛠️ 自訂卷積矩陣")
            kernel = np.zeros((size, size), dtype=np.float32)
            for r in range(size):
                cols = st.columns(size)
                for c in range(size):
                    default = 1.0 if (r == size // 2 and c == size // 2) else 0.0
                    kernel[r, c] = cols[c].number_input(
                        f"k{r}{c}", -10.0, 10.0, default, 0.1, format="%.2f", key=f"k_{size}_{r}_{c}"
                    )
            p["custom_kernel"] = kernel
    with t_dct:
        p["enable_dct"] = st.checkbox("啟用 8x8 DCT 轉換", value=False)
        st.caption("啟用時：左為裁成 8 的倍數的灰階圖，中為 DCT 係數圖，右為 IDCT 還原圖。")
    with t_arn:
        p["enable_arnold"] = st.checkbox("啟用 Arnold 水印置亂 (會裁成正方形)", value=False)
        p["arnold_k"] = st.slider("參數 k (變換核心)", 1, 10, 1, 1)
        p["arnold_r"] = st.slider("置亂變換次數 r", 1, 100, 15, 1)
        st.caption("啟用時：左為正方形原圖，中為置亂圖，右為利用週期逆變換還原的結果。")

    if p["enable_dct"] and p["enable_arnold"]:
        st.warning("DCT 與 Arnold 同時啟用時，只會顯示 DCT 結果。")

    # ---- 處理與顯示 ----
    try:
        with st.spinner("處理中..."):
            left, mid, right, mode = process_image(input_img, p)
    except ValueError as e:
        st.error(str(e))
        return

    st.subheader("處理結果")
    if mode == "normal":
        c1, c2 = st.columns(2)
        c1.image(left, caption="前處理圖 (原圖)", use_container_width=True)
        c2.image(right, caption="處理後輸出影像", use_container_width=True)
    else:
        mid_caption = "DCT 係數 (log 尺度)" if mode == "dct" else "Arnold 置亂圖"
        c1, c2, c3 = st.columns(3)
        c1.image(left, caption="前處理圖", use_container_width=True)
        c2.image(mid, caption=mid_caption, use_container_width=True)
        c3.image(right, caption="最終還原結果", use_container_width=True)


if __name__ == "__main__":
    main()
