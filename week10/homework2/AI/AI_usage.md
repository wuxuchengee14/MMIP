# AI 使用紀錄

- Codex 協助撰寫操作面板、原始錄影流程、題庫、VideoRAG、聊天室、評估與說明。
- 示範旁白由 Windows `System.Speech` 繁中語音產生。原始畫面為自建模擬裝置的實際瀏覽器操作錄製。
- Whisper 轉錄實際成片音軌，Qwen3-VL 產生畫面註記與附引用的答案，BGE 編碼供檢索。逐題輸出及判分保留在 `Output/evaluation.json`。
