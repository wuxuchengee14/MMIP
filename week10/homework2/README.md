# Week 10 Homework 2 多輪對話 VideoRAG

EriXNet 影片操作助手回答 3C 操作問題。資料庫有三支原創裝置模擬操作錄影，其中兩支有繁中合成旁白，另一支完全無音軌。對話可以省略上一輪的裝置名稱、切換裝置，並透過時間引用回到影片片段。

| 作業項目 | 對應資料 |
|---|---|
| 錄製有說話與無聲的操作影片（5 分） | [影片與旁白來源](Data/README.md) · [擴充座有聲片](Data/videos/dock.mp4) · [鍵盤有聲片](Data/videos/keyboard.mp4) · [行動電源無聲片](Data/videos/battery.mp4) |
| 改編 VideoRAG 並實作多輪聊天（10 分） | [完整報告](Output/report.md) · [逐題結果](Output/evaluation.json) · [聊天畫面](Output/chat_desktop.png) |

## 執行方式

在 `homework2` 資料夾開啟 PowerShell。沿用原本有 CUDA 版 PyTorch 的 `MMIP_LLM` 環境。第一次可能下載約 4.7 GB 的模型，可重用 Homework 1 的 BGE 模型。

```powershell
conda activate MMIP_LLM
python -m pip install -r .\requirements.txt
python -m playwright install ffmpeg
powershell -ExecutionPolicy Bypass -File .\run_homework2.ps1
powershell -ExecutionPolicy Bypass -File .\run_homework2.ps1 -Stage ui
```

開啟 <http://127.0.0.1:5011/>。預設執行索引、量化測試及報告，沿用已附的原始錄影。`-Stage record` 重新錄製操作影片，`-Stage index` 重建索引，`-Stage evaluate` 重跑測試，`-Stage package` 建立 ZIP。聊天室程序可用 `Ctrl+C` 停止。

適合驗收的對話

1. 「Dock D4 擴充座第一步連接主機時，用的是哪種連接埠？」
2. 「插上螢幕線後，旁白說要等幾秒？」點回覆的 `0:07–0:14` 查看音訊和畫面。
3. 「換到藍牙鍵盤，示範進入配對模式時燈號是什麼顏色？」
4. 「最後已連上的裝置名稱呢？」

另一組無聲片可先問「Charge C2 行動電源的初始顯示電量是多少？」再追問「開啟低電流模式後，狀態燈是什麼顏色？」。

## 影片與重新配音

畫面由自建互動操作面板實際執行按鈕操作後，以 Playwright 錄製。預設口白是 Windows 繁中語音合成。如果老師將「自行錄製有說話」限定為本人用麥克風錄音，可依 [原句及 WAV 命名](Data/README.md) 改用 `-VoiceDir`，整套流程會重新轉錄與評估實際音軌。

## 參考資料

- VideoRAG 的動態檢索及選取影片畫格，使用多模態模型整合來源。 [Jeong et al., ACL 2025](https://aclanthology.org/2025.findings-acl.1096/)
- 將 ASR 與視覺證據對齊為可供檢索的片段。 [Luo et al., NeurIPS 2025](https://arxiv.org/abs/2411.13093)
