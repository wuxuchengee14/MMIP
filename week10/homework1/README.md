# Week 10 Homework 1 多輪對話 RAG

3C 商城商品客服可以讀取目前商品的規格、退貨和保固資料，也能處理接續追問與換商品。每則回答可展開原始引用。作業含自製資料、實際 embedding、18 組檢索參數比較、三種提示比較、獨立多輪測試，以及瀏覽器介面。

[作業報告](Output/report.md) · [資料說明](Data/README.md) · [桌面操作實例](Output/chat_desktop.png) · [手機操作實例](Output/chat_mobile.png)

在本作業的 `homework1` 資料夾開啟 PowerShell。可以沿用 `MMIP_LLM`（Python 3.12、PyTorch 2.9.1+cu128）。若建立新環境，先安裝 PyTorch 的 CUDA wheel，再補安裝本作業套件。

```powershell
conda activate MMIP_LLM
python -m pip install -r requirements.txt
./run_homework1.ps1
```

在瀏覽器開啟 `http://127.0.0.1:5010`。輸入「EX-101 可以同時接幾台外接螢幕？」後，追問「它的保固期限幾個月？」，最後可以改查其他型號。查庫存或即時售價會遇到資料缺失情境。

| 操作 | 指令 |
|---|---|
| 重新產生固定的知識庫及 QA | `./run_homework1.ps1 -Stage data` |
| 重跑開發集選參數、提示比較與固定測試 | `./run_homework1.ps1 -Stage experiment` |
| 由實際輸出重建報告、比較圖與實驗向量檔 | `./run_homework1.ps1 -Stage report` |
| 將已驗證的成果打包 | `./run_homework1.ps1 -Stage package` |

首次執行會把固定版本 BGE 與 Qwen 模型下載至 `.runtime`，若本機 Week 9 的 Qwen 快取仍在可直接沿用。模型與重建索引的快取位於 `.runtime`，繳交包只附實驗所用向量與必要成果。重跑實驗會更新 `Output` 的結果檔。
