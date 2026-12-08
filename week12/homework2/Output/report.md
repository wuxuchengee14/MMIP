# Homework 2 多模態 AI Agent

## 八個影像 Function

| 函式 | 用途 |
|---|---|
| `inspect_image` | 檢查圖檔尺寸、模式、亮度與雜湊。 |
| `split_overlap` | 建立左右兩張有重疊區的影像。 |
| `stitch_images` | 用 SIFT 配對及位移一致性估計兩圖對齊，融合重疊區。 |
| `crop_image` | 以正規化範圍裁切。 |
| `resize_image` | 保留長寬比縮放。 |
| `adjust_contrast` | 調整對比。 |
| `annotate_image` | 在圖上加入短標籤。 |
| `describe_scene` | 用 Qwen3-VL 讀取原始畫面並回報主體。 |

第九個 `acquire_photo` 透過 HTTPS 取得 NASA 公開照片並核對雜湊。本次線上示範用 NASA 官方 JPEG，快取對照使用同一份已下載的 Wikimedia NASA 圖檔，以固定資料避免網路時間干擾。 [NASA 原始說明](https://science.nasa.gov/resource/blue-marble/) · [對照照片](https://commons.wikimedia.org/wiki/File:NASA_Earth_America_2002.jpg)

## 取得影像、拼接與後處理

實際網路取得 1920 × 1200 圖片。SIFT 路徑得到 2325 組位移內點，拼接大小 1920 × 1200，重疊區的平均絕對像素誤差 0.0000。輸入是同一張照片的兩張平移重疊裁切，對齊方式適用於平移型拼接。
後處理完成裁切、縮放、對比及標示。視覺模型回傳「藍色的地球，宛如一顆美麗的藍色瑪利。」。 [影像工具回傳截圖](image_function_returns.png) · [拼接前後截圖](image_stitching.png) · [線上執行](online.json) · [後處理](postprocessing.json)

## 相同問題的快取對照

| 條件 | 耗時 | 輸出像素 |
|---|---:|---|
| 關閉快取 | 8.8477 秒 | 與原圖一致 |
| 冷快取 | 5.5662 秒 | 與原圖一致 |
| 暖快取，3 次中位數 | 0.0119 秒 | 與原圖一致 |

快取索引包括相同提問、圖檔雜湊、模型版本與程式雜湊。暖快取直接復原先前已驗證的檔案與結果，沒有重新執行模型或函式。三個條件的拼接成品雜湊相同，平均絕對像素誤差皆為 0.0。 [逐次結果](cache.json)

## 語音對話

第十個 `text_to_speech` 使用 Windows 繁中語音產生 WAV，第十一個 `speech_to_text` 使用 Whisper base。實測合成的語音題目交給 Whisper 轉寫，再交給 Agent 呼叫影像函式，最後合成答覆。
辨識「請使用工具查看拼接完成的圖片,告訴我它的寬度和高度。」，回答「拼接完成的圖片 panorama.png 的寬度為 2048 像素，高度為 2048 像素。」。 [音訊與工具紀錄](voice.json) · [提問 WAV](speech/input.wav) · [回覆 WAV](speech/reply.wav) · [語音介面測試](voice_browser.png)
