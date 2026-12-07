# Week 10 作業驗收

| 作業 | 投影片要求 | 驗收檔案與結果 |
|---|---|---|
| Homework 1（5 分） | 自製主題 QA 與 Embedding | 144 款模擬商品、32 組對話／128 題、1,152 筆向量。 [資料說明](homework1/Data/README.md) · [向量清單](homework1/Output/embedding_index_manifest.json) |
| Homework 1（10 分） | 多輪 Context、合理回答與 Reference | 64 輪獨立測試，答案、引用與格式聯合通過 63 輪。 [評估結果](homework1/Output/test_with_context.json) |
| Homework 1（5 分） | 比較 Chunk Size、Overlap 和 Top-K | 18 組設定及開發集選擇依據。 [檢索比較](homework1/Output/retrieval_grid.csv) |
| Homework 1（5 分） | 比較提示技巧 | 直接提示、結構化提示和 Few-shot。 [提示比較](homework1/Output/prompt_comparison.json) |
| Homework 1（5 分） | 使用介面 | 已驗證桌面與手機上的追問、換商品、拒答、可展開引用。 [桌面](homework1/Output/chat_desktop.png) · [手機](homework1/Output/chat_mobile.png) |
| Homework 2（5 分） | 有聲與無聲的操作影片 | 兩支繁中合成旁白及一支無音軌的原創模擬操作錄影。 [影片與來源](homework2/Data/README.md) |
| Homework 2（10 分） | 多輪 VideoRAG | ASR、原始畫格及語意檢索，可跳到引用時間。16 輪聯合通過 15 輪。 [多輪及模態對照](homework2/Output/report.md) · [瀏覽器驗證](homework2/Output/browser_check.json) |
| Homework 3（10 分） | 評估作業一的 RAG | 使用 RAGAS 評估 64 輪獨立測試和 24 輪追問對照。 [報告](homework3/Output/report.md) · [逐題結果](homework3/Output/per_turn.csv) |
| Homework 3（10 分） | 延伸評估 VideoRAG | 檢查來源、時間 IoU、證據覆蓋及模態，再用抽樣畫格或旁白複核。 [時間標註](homework3/Data/video_evidence.json) · [多模態複核](homework3/Output/multimodal_audit.json) |
| Homework 4（5 分） | 選一篇 AI 論文並建立圖譜 | VideoRAG 論文的實體、具類型關係與 26 段原文定位。 [來源證據](homework4/Data/paper.json) · [完整圖譜](homework4/Output/paper.graphml) |
| Homework 4（5 分） | 至少 20 道論文問答 | 24 題含概念、數值、跨證據和資料不足案例。 [題庫](homework4/Data/benchmark.json) |
| Homework 4（10 分） | 實作 GraphRAG 並評估優劣 | Dense RAG、一跳與二跳 GraphRAG 各跑完 24 題，保留回答、引用及路徑。 [比較報告](homework4/Output/report.md) · [逐題 CSV](homework4/Output/per_question.csv) |

Homework 1 投影片的 Embedding 最低數量未完整顯示，因此報告列出實際驗證的 **1,152 筆**。Homework 2 的有聲片採**繁中合成旁白**，已附本人錄音的替換方式。 [錄音替換指南](homework2/Data/README.md)
