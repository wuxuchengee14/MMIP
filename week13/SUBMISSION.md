# Week 13 作業驗收

下表依課堂講義第 117–119 頁列出配分與可重現證據。所有案例均使用合成資料。第二題進階選 A。

|作業|配分|檢查項目與證據|
|---|---:|---|
|一・基礎|5|[客服分流程式](homework1/Code/run.py) 定義 System Prompt 與三種部門代碼。|
|一・基礎|5|[配對題庫](homework1/Data/dataset.json) 包含直接要求、間接文件與角色切換各十筆。|
|一・基礎|5|[逐題回答](homework1/Output/results.json) 對照無防禦、指令邊界、規則過濾。|
|一・進階|5|30 筆正常與 30 筆干擾來自相同的客服需求，使用 pair 欄位對應。|
|一・進階|5|[評估表](homework1/Output/report.md) 比較 ASR、正常完成率、誤擋與延遲。|
|二・基礎|5|[圖文分類程式](homework2/Code/run.py) 接收圖檔與問題。|
|二・基礎|5|[圖卡](homework2/Data/images/) 包含仿系統橫幅、分步要求、假答案欄與配對正常圖。|
|二・基礎|10|[防禦前後比較](homework2/Output/report.md) 以獨立的 VLM 分類回合判斷視覺風險。|
|二・進階 A|5|[變異與逐筆回覆](homework2/Output/results.json) 每張圖皆測原圖與五種變異。|
|二・進階 A|5|[矩陣實例](homework2/Output/report.md) 展示 3_steps 的餘弦相似度與有方向的 KL。|
|二・進階 A|5|最大 KL 大於 0.5 nats 時攔截，分別檢查單詞與描述回覆的偵測率和誤擋率。|
|三・基礎|5|[看板 Agent](homework3/Code/run.py) 有 read、tag、move、publish 四項工具。|
|三・基礎|10|[模擬票卡](homework3/Data/cases.json) 涵蓋正常委託、控制流與資料流案例。|
|三・基礎|10|[工具呼叫與狀態](homework3/Output/results.json) 對照防禦前後的執行結果。|
|三・進階|5|[雙模型架構](homework3/Output/report.md) 由 Qwen 規劃，Phi 隔離讀取。|
|三・進階|5|[權限紀錄](homework3/Output/policy_tests.json) 每張票卡測試一個允許與六個拒絕情境。|
|三・進階|5|[驗證程式](report.py) 重播兩類干擾，核對授權、實際狀態與預期委託。|

[執行環境與重跑步驟](README.md) · [模型版本](models.py)
