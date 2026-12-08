# Homework 3 更全能的 AI Agent

## 兩個 Agent Skills

| Skill | 用途與實測 |
|---|---|
| [review-panorama-seam](../Skills/review-panorama-seam/SKILL.md) | 依重疊圖對齊拼接並檢查接縫與大小。生成的 `reviewed.png` 與原圖像素一致。 |
| [prepare-image-preview](../Skills/prepare-image-preview/SKILL.md) | 執行對比及預覽尺寸驗證。實際產生 480 × 480 的 `preview.png`。 |

兩個 Skill 皆由開源 Hugging Face smolagents 1.22.0 的 `ToolCallingAgent` 動態讀取及實測，作答模型為本機 Qwen3-4B。 [格式規格](https://agentskills.io/specification) · [開源 Agent](https://huggingface.co/docs/smolagents/en/reference/agents) · [拼接 trace](seam.json) · [預覽 trace](preview.json) · [三種結果的畫面](skill_results.png)

## 自行撰寫程式處理不支援的任務

自訂任務須處理 `B > max(R,G) + 28` 的像素，符合條件者改為 RGB(255,0,160)，其餘像素保留。Agent 讀完兩份 Skill 後選擇新程式動作，將自行生成的 Python 交給受限 AST 解譯器。解譯器支援有限的變數指定、RGB 通道、比較、加減與著色操作。檔案由受控影像工具讀寫。
獨立 NumPy 公式逐像素比對通過，符合條件的像素數為 **1,387,005**。 [Agent 寫的程式](custom/generated_filter.py) · [輸出圖](custom/filter.png)

## 展開 ReAct 的選擇

每一步的決策紀錄包含 2 個 Skill、11 個函式、1 個自寫程式選項與最後回覆。以下列出實際選擇與可核對的觀察。

1. `skill_seam` · 讀取 review-panorama-seam
2. `skill_preview` · 讀取 prepare-image-preview
3. `run_image_code` · 執行 generated_filter.py，產出 filter.png
4. `inspect_image` · 觀察 2048 × 2048
5. `final_answer` · filter.png 的尺寸為 2048×2048。

[逐步選項、函式參數與結果](custom.json) · [ReAct 截圖](react_trace.png)
