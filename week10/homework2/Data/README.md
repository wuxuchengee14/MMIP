# 原創 Video Corpus

三支影片由自建 EriXNet 操作模擬面板實際執行按鈕操作後錄製，各約 21 秒。兩支有合成繁中旁白，`battery.mp4` 沒有音軌。畫面上的裝置是虛構示範。原始影片、自製面板與可重錄腳本一併附上。

| 影片 | 00:00–00:07 | 00:07–00:14 | 00:14–00:21 | 音軌 |
|---|---|---|---|---|
| `dock.mp4` | 連接主機 | 連接 HDMI | 查看解析度 | 合成旁白 |
| `keyboard.mp4` | 選擇藍牙頻道 | 啟動配對 | 連線裝置 | 合成旁白 |
| `battery.mp4` | 查看電量 | 開低電流模式 | 連接配件 | 無音軌 |

`corpus.json` 記錄片名、別名和切片長度。`index/segments.json` 的旁白由 Whisper 從成片音軌轉錄，畫面註記由視覺模型從成片畫格產生。`benchmark.json` 存放評估題目和參考標註，只在評估時載入。

## 改成本人錄音

錄下面六句，每句輸出成個別的 PCM WAV 檔，建議每句在 6 秒內完成。放在同一資料夾，檔名如下。無聲片不需要錄音。

| 檔名 | 口白 |
|---|---|
| `dock-1.wav` | 外接螢幕以前，電源至少需要六十瓦。 |
| `dock-2.wav` | 插上螢幕線後，請等待五秒鐘。 |
| `dock-3.wav` | 確認設定前，請把螢幕切換為延伸模式。 |
| `keyboard-1.wav` | 這次示範使用第二組藍牙頻道。 |
| `keyboard-2.wav` | 開始配對時，配對鍵需要長按三秒。 |
| `keyboard-3.wav` | 選取裝置後，鍵盤就可以開始輸入。 |

結束本機聊天室，並在 `homework2` 資料夾執行下列命令。第一次使用重錄功能，先依主 README 安裝 Playwright 錄影支援。更換音軌之後，若要保留示範截圖與結果的一致性，應重新開啟聊天室拍攝新的對話截圖，再重新打包。

```powershell
powershell -ExecutionPolicy Bypass -File .\run_homework2.ps1 -Stage all -VoiceDir 'D:\my-voice-wavs'
powershell -ExecutionPolicy Bypass -File .\run_homework2.ps1 -Stage package
```
