# Week 10 Homework 3 評估 RAG 系統

本作業對 Homework 1 的文字 RAG 和 Homework 2 的 VideoRAG 重新評分。沿用兩份作業已存的生成結果，提供獨立的評估程式、輸入快照、量化結果與失敗案例。

| 作業要求 | 實作 | 檔案 |
|---|---|---|
| 基礎（10 分） | 用 RAGAS 評估實際文字生成。計算 Context Precision、Context Recall、Faithfulness，使用同題配對比較保留及關閉歷史。 | [完整報告](Output/report.md) · [逐題 CSV](Output/per_turn.csv) |
| 進階（10 分） | 把文字 RAGAS 延伸到畫面註記與 ASR，再評估影片 ID、引用時間、證據覆蓋率及模態，用原始抽樣畫格複核。 | [時間證據標註](Data/video_evidence.json) · [多模態複核](Output/multimodal_audit.json) |

## 本機重跑

沿用 `MMIP_LLM` 的 CUDA PyTorch。腳本會在本作業的 `.runtime` 內建立隔離的 Python 評估環境。首次執行會下載評審模型，若同一台電腦已執行 Homework 2，可重用它的 Qwen3-VL 權重。輸入資料及評分過程在本機，無須 API 金鑰。

在 `homework3` 資料夾開啟 PowerShell 並執行

```powershell
conda activate MMIP_LLM
powershell -ExecutionPolicy Bypass -File .\run_homework3.ps1
```

| 選項 | 用途 |
|---|---|
| `-Stage setup` | 安裝本作業使用的 RAGAS 和工具 |
| `-Stage prepare` | 從同層 Homework 1、2 重建評估快照，需要上游作業的原始結果 |
| `-Stage metrics` | 重跑文字 RAGAS、影片時間和模態指標 |
| `-Stage video` | 重抽 MP4 畫格、執行 RAGAS MultiModalFaithfulness 複核 |
| `-Stage report` | 從結果重建報告、CSV 和圖表 |
| `-Stage package` | 驗證並打包繳交 ZIP |

ZIP 附有凍結輸入 `Data/frozen_runs.json` 和用於抽樣的三支原始 MP4。獨立解壓也能重跑評估。若將前作業旁白換成新音軌，需先更新影片時間窗及來源 SHA-256，再執行 `-Stage prepare`。遇到顯示記憶體較小的機器，可使用 `-BatchSize 4`。

## 資料與來源

- [RAGAS 論文](https://aclanthology.org/2024.eacl-demo.16/) · [Faithfulness 定義](https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/)
- [VideoRAG 論文](https://aclanthology.org/2025.findings-acl.1096/) · [區間與音軌標註](Data/video_evidence.json)
