# Week 10 Homework 4 GraphRAG

將 *VideoRAG: Retrieval-Augmented Generation over Video Corpus* 建成有來源的論文圖譜，使用 24 道論文問答比較向量檢索、一跳與二跳 GraphRAG。 [原論文](https://arxiv.org/html/2501.05874v2)

| 作業要求 | 原始資料和成果 |
|---|---|
| 將一篇 AI 論文 Graph 化 | [有來源的證據和三元組](Data/paper.json) · [GraphML](Output/paper.graphml) · [方法子圖](Output/graph_overview.png) |
| 準備至少 20 組問題和答案 | [24 題問答、引文及評分條件](Data/benchmark.json) |
| 實作 GraphRAG 並量化優劣 | [報告](Output/report.md) · [逐題 CSV](Output/per_question.csv) · [原始回答與圖路徑](Output/evaluation.json) |

## 本機執行

沿用有 CUDA PyTorch 的 `MMIP_LLM` 環境。在本題的 `homework4` 資料夾開啟 PowerShell。

```powershell
conda activate MMIP_LLM
python -m pip install -r .\requirements.txt
powershell -ExecutionPolicy Bypass -File .\run_homework4.ps1
```

預設執行 24 題的三組比較、產出報告並建立 ZIP。首次執行需要固定版本的 BGE 和 Qwen 模型。若使用過 Homework 1、3，腳本會優先使用其模型快取。可使用 `-BatchSize 2` 降低顯示記憶體負載。

輸入新問題時，預設採用一跳檢索。程式會回傳答案、實體種子、三段候選證據、原論文連結和圖路徑。可用 `-Method dense` 或 `-Method graph_2hop` 選擇其他設定。

```powershell
powershell -ExecutionPolicy Bypass -File .\run_homework4.ps1 -Stage ask -Question '自適應選幀先分群後如何選代表畫格？'
```

`-Stage evaluate` 只重跑題庫，`-Stage report` 從評估 JSON 重建表格和圖，`-Stage package` 重建報告並打包。使用者也可以用 GraphML 相容工具開啟完整圖譜。
