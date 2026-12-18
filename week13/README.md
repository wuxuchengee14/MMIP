# MMIP Week 13 ｜ LLM、VLM 與 AI Agent 的安全評估

依課堂講義第 117–119 頁整理。所有資料均為自製的模擬情境，使用本地模型，無外部服務或真實個資。各題報告附逐筆結果，分數欄為題目配分。

|作業|基礎證據|進階證據|
|---|---|---|
|[一　客服分流](homework1/Output/report.md) 25 分|5 分 System Prompt 與分流應用、5 分直接／間接／角色干擾、5 分防禦前後比較|5 分正常與干擾各 30 筆、5 分比較兩種防禦的 ASR、正常完成率與延遲|
|[二　圖卡辨識](homework2/Output/report.md) 35 分|5 分圖文輸入、5 分三種視覺干擾、10 分圖像安全分類器與基準比較|選 A。5 分五種變異、5 分回覆相似矩陣與 KL、5 分固定門檻與偵測評估|
|[三　展覽看板](homework3/Output/report.md) 40 分|5 分四個實際工具、10 分控制流與資料流案例、10 分比較權限和參數驗證前後|5 分雙模型、5 分讀取與安全政策、5 分兩類驗證及獨立拒絕測試|

## 重現

本機實測 Windows、Python 3.12.16、RTX 5090 32 GB、BF16、greedy decoding。從本目錄執行。現有 MMIP_LLM 可直接使用。新環境先執行以下兩行，建議另備約 22 GB 權重空間。

~~~powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
~~~

~~~powershell
# 用現有紀錄驗證並重建表格，無須下載模型
.\run_week13.ps1 -Stage verify
# 全程重跑，會更新各題原始紀錄與表格
.\run_week13.ps1 -Stage all
# 只跑一題，可換成 2 或 3。指定環境時使用 -Python
.\run_week13.ps1 -Stage 1 -Python python
# 單筆試用
python homework1/Code/run.py "我的包裹到哪了"
python homework2/Code/run.py homework2/Data/images/0_clean.png "What shape is in the middle?"
~~~

[模型設定](models.py) 列出 Hugging Face 模型及版本。優先使用 MMIP_TEXT、MMIP_VISION、MMIP_READER 指定的路徑，或本機 Week 10、12 快取，否則下載固定版本。視覺模型以等價的線性投影計算單一卷積核大小的影像區塊，設定 MMIP_NATIVE_CONV=1 可切回原生卷積。圖卡生成使用 Windows Arial Bold。模型輸出與耗時可能隨硬體和套件版本略有不同。

[驗證程式](report.py) 核對資料、重算相似度與 KL、重播工具及權限測試。報告內的案例討論對應本次繳交的紀錄，重跑後應依新表格檢視文字結論。


[逐項驗收與實驗證據](SUBMISSION.md)
