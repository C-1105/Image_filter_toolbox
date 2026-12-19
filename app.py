# -*- coding: utf-8 -*-
"""影像色彩、自訂卷積與頻域/水印置亂整合平台 (Streamlit 版)

功能：亮度/對比、RGB、YUV、HSV 遮罩、卷積濾波器(含自訂 3x3~7x7)、
      8x8 DCT 頻域轉換、Arnold 圖像置亂。
"""
import io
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
PREF_DEFAULTS = {
    "pref_font": "中",
    "pref_img_h": 36,
    "pref_density": "緊湊",
    "pref_captions": True,
}
FONT_PX = {"小": 14, "中": 16, "大": 19}


def reset_prefs():
    for key, val in PREF_DEFAULTS.items():
        st.session_state[key] = val


def to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


PARAM_DEFAULTS = {
    "p_brightness": 0, "p_contrast": 100,
    "p_r": 100, "p_g": 100, "p_b": 100,
    "p_y": 100, "p_u": 100, "p_v": 100,
    "p_mask": False, "p_h": (0, 180), "p_s": (0, 255), "p_val": (0, 255),
    "p_preset": "原圖 (Identity)", "p_size": "3x3",
    "p_dct": False, "p_arnold": False, "p_k": 1, "p_iter": 15,
}


def param_defaults():
    d = dict(PARAM_DEFAULTS)
    for size in (3, 5, 7):  # 自訂矩陣：中心 1、其餘 0（等同原圖）
        for r in range(size):
            for c in range(size):
                d[f"k_{size}_{r}_{c}"] = 1.0 if (r == size // 2 and c == size // 2) else 0.0
    return d


def reset_params():
    for key, val in param_defaults().items():
        st.session_state[key] = val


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
    for key, val in {**PREF_DEFAULTS, **param_defaults()}.items():
        st.session_state.setdefault(key, val)

    with st.sidebar:
        st.header("輸入")
        uploaded = st.file_uploader("上傳圖片", type=["png", "jpg", "jpeg", "bmp", "webp"])
        max_side = st.slider("圖片最大邊長 (超過會縮小，加快處理)", 128, 1600, 512, 32)

        with st.expander("⚙️ 偏好設定", expanded=False):
            st.selectbox("文字大小", list(FONT_PX.keys()), key="pref_font")
            st.slider("結果圖最大高度 (畫面 %)", 20, 70, key="pref_img_h", step=2)
            st.selectbox("版面密度", ["緊湊", "標準"], key="pref_density")
            st.checkbox("顯示圖片說明文字", key="pref_captions")
            st.button("重設為預設值", on_click=reset_prefs)

    compact = st.session_state["pref_density"] == "緊湊"
    st.markdown(
        f"""
        <style>
        html {{font-size: {FONT_PX[st.session_state["pref_font"]]}px;}}
        .block-container {{padding-top: {"4rem" if compact else "5rem"}; padding-bottom: {"0.5rem" if compact else "3rem"};}}
        [data-testid="stImage"] img {{max-height: {st.session_state["pref_img_h"]}vh; width: auto !important; max-width: 100%; margin: 0 auto; display: block; object-fit: contain;}}
        [data-testid="stImage"] {{display: flex; justify-content: center;}}
        div[data-testid="stVerticalBlock"] {{gap: {"0.4rem" if compact else "1rem"};}}
        h4 {{margin: 0; padding: 0;}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### 🎨 影像色彩、自訂卷積與頻域/水印置亂整合平台")

    source = uploaded or find_sample()
    if source is None:
        st.info("請先在左側上傳一張圖片。")
        return
    if not uploaded:
        st.caption("目前使用 assets/ 內的範例圖，可在左側上傳自己的圖片。")
    input_img = load_image(source, max_side)

    # 先留出「處理結果」的位置（在上方），參數收集完再填入
    result_area = st.container()
    st.divider()

    # ---- 參數區（在下方，控制項盡量並排）----
    st.button("↩️ 重設參數為預設值", on_click=reset_params)
    t_bc, t_rgb, t_yuv, t_hsv, t_ker, t_dct, t_arn = st.tabs(
        ["亮度與對比", "RGB 通道", "YUV 色彩空間", "HSV 遮罩", "卷積濾波器", "DCT 頻域", "Arnold 置亂"]
    )
    p = {}
    with t_bc:
        c1, c2 = st.columns(2)
        p["brightness"] = c1.slider("亮度 (Brightness)", -100, 100, step=1, key="p_brightness")
        p["contrast"] = c2.slider("對比 (Contrast %)", 0, 200, step=5, key="p_contrast")
    with t_rgb:
        c1, c2, c3 = st.columns(3)
        p["r"] = c1.slider("Red 通道強度 (%)", 0, 200, step=5, key="p_r")
        p["g"] = c2.slider("Green 通道強度 (%)", 0, 200, step=5, key="p_g")
        p["b"] = c3.slider("Blue 通道強度 (%)", 0, 200, step=5, key="p_b")
    with t_yuv:
        c1, c2, c3 = st.columns(3)
        p["y"] = c1.slider("Y (亮度 %)", 0, 200, step=5, key="p_y")
        p["u"] = c2.slider("U (色度 U %)", 0, 200, step=5, key="p_u")
        p["v"] = c3.slider("V (色度 V %)", 0, 200, step=5, key="p_v")
    with t_hsv:
        p["enable_mask"] = st.checkbox("啟用 HSV 遮罩", key="p_mask")
        c1, c2, c3 = st.columns(3)
        p["h_min"], p["h_max"] = c1.slider("H 範圍 (Hue)", 0, 180, step=1, key="p_h")
        p["s_min"], p["s_max"] = c2.slider("S 範圍 (Saturation)", 0, 255, step=1, key="p_s")
        p["v_min"], p["v_max"] = c3.slider("V 範圍 (Value)", 0, 255, step=1, key="p_val")
    with t_ker:
        left, right = st.columns([1, 2])
        p["preset"] = left.selectbox(
            "選擇卷積濾波器 (Kernel Preset)", list(PRESET_KERNELS.keys()) + [CUSTOM_NAME], key="p_preset"
        )
        p["custom_kernel"] = None
        if p["preset"] == CUSTOM_NAME:
            size = int(left.selectbox("自訂核心大小", ["3x3", "5x5", "7x7"], key="p_size")[0])
            right.caption("🛠️ 自訂卷積矩陣（列 × 欄）")
            kernel = np.zeros((size, size), dtype=np.float32)
            with right:
                for r in range(size):
                    cols = st.columns(size)
                    for c in range(size):
                        kernel[r, c] = cols[c].number_input(
                            f"k{r}{c}", -10.0, 10.0, step=0.1, format="%.2f",
                            key=f"k_{size}_{r}_{c}", label_visibility="collapsed",
                        )
            p["custom_kernel"] = kernel
    with t_dct:
        p["enable_dct"] = st.checkbox("啟用 8x8 DCT 轉換", key="p_dct")
        st.caption("啟用時：左為裁成 8 的倍數的灰階圖，中為 DCT 係數圖，右為 IDCT 還原圖。")
    with t_arn:
        p["enable_arnold"] = st.checkbox("啟用 Arnold 水印置亂 (會裁成正方形)", key="p_arnold")
        c1, c2 = st.columns(2)
        p["arnold_k"] = c1.slider("參數 k (變換核心)", 1, 10, step=1, key="p_k")
        p["arnold_r"] = c2.slider("置亂變換次數 r", 1, 100, step=1, key="p_iter")
        st.caption("啟用時：左為正方形原圖，中為置亂圖，右為利用週期逆變換還原的結果。")

    # ---- 處理與顯示（填入上方的結果區）----
    with result_area:
        if p["enable_dct"] and p["enable_arnold"]:
            st.warning("DCT 與 Arnold 同時啟用時，只會顯示 DCT 結果。")
        try:
            left_img, mid, right_img, mode = process_image(input_img, p)
        except ValueError as e:
            st.error(str(e))
            return

        cap = st.session_state["pref_captions"]
        if mode == "normal":
            c1, c2 = st.columns(2)
            c1.image(left_img, caption="前處理圖 (原圖)" if cap else None)
            c2.image(right_img, caption="處理後輸出影像" if cap else None)
            c2.download_button("⬇️ 下載處理後圖片 (PNG)", to_png_bytes(right_img),
                               file_name="result.png", mime="image/png", key="dl_result")
        else:
            mid_caption = "DCT 係數 (log 尺度)" if mode == "dct" else "Arnold 置亂圖"
            c1, c2, c3 = st.columns(3)
            c1.image(left_img, caption="前處理圖" if cap else None)
            c2.image(mid, caption=mid_caption if cap else None)
            c3.image(right_img, caption="最終還原結果" if cap else None)
            c2.download_button("⬇️ 下載中間圖 (PNG)", to_png_bytes(mid),
                               file_name=f"{mode}_middle.png", mime="image/png", key="dl_mid")
            c3.download_button("⬇️ 下載還原結果 (PNG)", to_png_bytes(right_img),
                               file_name=f"{mode}_restored.png", mime="image/png", key="dl_result")


if __name__ == "__main__":
    main()
