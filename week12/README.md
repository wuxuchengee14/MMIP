# Week 12 AI Agent

| 作業 | 成果 |
|---|---|
| Homework 1 LLM AI Agent | [函式、兩項任務及六種設定](homework1/Output/report.md) |
| Homework 2 多模態 AI Agent | [影像工具、線上取圖、拼接、快取及語音](homework2/Output/report.md) |
| Homework 3 更全能的 AI Agent | [兩個 Skills、自寫像素程式與 ReAct 選擇](homework3/Output/report.md) |

在本作業資料夾開啟 PowerShell。沿用 `MMIP_LLM` 的 CUDA PyTorch。首次執行會建立隔離的評估環境並取得本機模型權重。如果本機 `week10_homework` 的模型仍在，就會重用 Qwen、Whisper 和 Qwen3-VL。

```powershell
conda activate MMIP_LLM
powershell -ExecutionPolicy Bypass -File .\run_week12.ps1 -Stage setup
powershell -ExecutionPolicy Bypass -File .\run_week12.ps1 -Stage all
powershell -ExecutionPolicy Bypass -File .\run_week12.ps1 -Stage ui
```

閱覽與語音操作介面為 <http://127.0.0.1:5012/>。可直接在瀏覽器錄音或上傳語音檔。Windows 語音合成使用已安裝的繁中語音。影像與語音推論在本機執行，線上照片的取得步驟需要網路。

| 環節 | 參數 |
|---|---|
| 只重跑某一題 | `-Stage homework1`、`-Stage homework2` 或 `-Stage homework3` |
| 重建三份報告 | `-Stage report` |
| 重新測試並截圖 | 先啟動 `-Stage ui`，從另一終端機執行 `-Stage verify`，需有 Microsoft Edge |
| 重新打包 | `-Stage package` |

[逐項驗收](SUBMISSION.md)
