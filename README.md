# 🎨 Image Filter Toolbox

影像色彩、自訂卷積與頻域／水印置亂整合平台，使用 Streamlit 製作。上傳圖片後即可即時調整參數並觀察結果。

## 功能

| 模組 | 說明 |
| --- | --- |
| 亮度與對比 | 調整亮度與對比 |
| RGB / YUV | 各通道強度調整 |
| HSV 顏色遮罩 | 以 H、S、V 區間擷取特定顏色 |
| 卷積濾波器 | 預設濾波器（模糊、邊緣偵測、銳化、浮雕）與自訂 3x3 ~ 7x7 矩陣 |
| 8x8 DCT | 顯示 DCT 係數圖與 IDCT 還原圖 |
| Arnold 置亂 | 以參數 k、次數 r 置亂圖片，並利用週期逆變換還原 |

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 專案結構

```
image-filter-toolbox/
├─ app.py             # Streamlit 主程式
├─ requirements.txt   # 套件清單（部署時自動安裝）
├─ assets/            # 範例圖片（放一張圖進來，沒上傳時會自動當範例）
└─ README.md
```

## 部署 (Streamlit Community Cloud)

1. 把此專案推上 GitHub。
2. 到 [share.streamlit.io](https://share.streamlit.io) 登入並選擇 **New app**。
3. 選擇此 repository，Main file path 填 `app.py`，按 Deploy。

## 備註

- 為了讓網頁不卡頓，圖片最長邊預設縮到 512 像素，可在左側欄調整。
- DCT 與 Arnold 同時啟用時，只顯示 DCT 結果。
