# Week 10 Homework 3 評估 RAG 系統

## 評估資料

以 Homework 1、2 已保存的真實模型輸出為輸入，維持原來的題目、候選片段排序和模型答案。Homework 1 使用獨立測試的 64 輪，另有同一批 24 則追問的關閉歷史對照。Homework 2 使用 3 支自製操作片、16 輪既有問答、模態對照及兩組指涉相同問句的對照。輸入快照保留上游檔案的 SHA-256，可核對資料來源。 [評估快照](../Data/frozen_runs.json)

RAGAS 版本為 `0.2.15`，語意評審使用 `Qwen/Qwen3-4B-Instruct-2507`，在 `NVIDIA GeForce RTX 5090` 本機推論。模型與受測系統的模型權重不同，同屬 Qwen 家族。 [RAGAS 論文](https://aclanthology.org/2024.eacl-demo.16/) · [語意評審模型](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

## 基礎（10 分）文字 RAG

- **Context Precision** 使用 RAGAS 的非 LLM 指標及 `ExactMatch`，依檢索排序計算命中正確片段的精度。
- **Context Recall** 使用 RAGAS 的非 LLM 指標及 `ExactMatch`，計算金標片段覆蓋率。Recall 和 Precision 排除無金標的拒答題。
- **Faithfulness** 由 RAGAS 從答案抽取陳述，交由本機 LLM 判斷擷取到的文字是否支持各陳述。同一題的兩種設定使用相同、由完整對話解析的評估問句。評審輸入包含原答案和實際取回的上下文。只有提供實質答案的輪次進入 Faithfulness 分母。 [Faithfulness 定義](https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/)
- **聯合通過**沿用上游嚴格規則，要求目標事實、來源引用與格式同時通過。拒答題保留於此分母。

| 設定 | RAGAS Precision | RAGAS Recall | RAGAS Faithfulness | 答案與引用聯合通過 |
|---|---:|---:|---:|---:|
| 獨立測試 | 96.9%（n=56） | 100.0%（n=56） | 94.5%（n=55） | 98.4%（n=64） |
| 同批追問，保留歷史 | 100.0%（n=24） | 100.0%（n=24） | 100.0%（n=23） | 95.8%（n=24） |
| 同批追問，關閉歷史 | 4.2%（n=24） | 4.2%（n=24） | 83.3%（n=24） | 4.2%（n=24） |

同題配對比較的聯合通過差是 **+91.7 個百分點**。以 16 段對話為單位做 2,000 次群組 bootstrap，95% 區間為 79.2 至 100.0 個百分點。 [比較明細](paired_bootstrap.json)

### 評審校準與案例

| 控制題 | 預期 Faithfulness | 實測 |
|---|---:|---:|
| `supported_same_device` | 1 | 1.0 |
| `wrong_value` | 0 | 0.0 |
| `wrong_device_attribution` | 0 | 0.0 |
| `supported_but_wrong_target` | 1 | 1.0 |

`test-01/2` 回答「36 個月」，但金標是「EX-179：有限保固期限為 12 個月。」。引用的是 EX-204-06:0, EX-207-06:0。Faithfulness 可確認陳述有資料支持，仍須配合目標商品及引用判定。

`test-03/3` 回答「攝氏 47 度」，引用內容記載「EX-204：散熱測試中量得的外殼溫度上限為攝氏 47 度。」。本題通過答案和引用規則，文字評審給了 0 分，是需要人工核對的個案。

## 進階（10 分）VideoRAG

延用 Context Recall 和 Faithfulness，再增加**影片身分、證據時間、模態與引用**檢查。文字 Faithfulness 使用原系統可見的影片畫面註記與 ASR，依各條件遮罩被關閉的通道。另用 RAGAS `MultiModalFaithfulness` 交叉核對原片抽出的 JPEG 或原 ASR，避免只依賴畫面註記。時間窗由實際 MP4 的設備面板狀態及旁白語音區間量得。視覺取樣為 10 fps，音訊按語句標近似開始與結束。 [影片證據標註](../Data/video_evidence.json) · [成片區間量測](video_boundaries.json) · [VideoRAG 論文](https://aclanthology.org/2025.findings-acl.1096/)

- **時間 IoU** 為預測區間與金標區間的交集除以聯集，0.50 為命中門檻。
- **金標覆蓋率** 為交集除以金標長度，0.90 為命中門檻。對句子較短的影片問答，可以覆蓋完整證據但仍有偏低的時間 IoU。
- **時間聯合通過** 須答對、格式有效、引用來自正確影片及模態，且所有引用都達到 90% 金標覆蓋。不可回答題要求正常拒答且無引用。

| 設定 | 片段 ID Recall | tIoU ≥ .50 召回 | 覆蓋 ≥ .90 召回 | 文字 Faithfulness | 時間聯合通過 |
|---|---:|---:|---:|---:|---:|
| 完整影片問答 16 輪 | 100.0%（n=14） | 92.9%（n=14） | 100.0%（n=14） | 92.3%（n=13） | 93.8%（n=16） |
| 關閉歷史 16 輪 | 100.0%（n=14） | 92.9%（n=14） | 100.0%（n=14） | 92.3%（n=13） | 93.8%（n=16） |
| 無聲影片題，只用旁白 | 0.0%（n=3） | 0.0%（n=3） | 0.0%（n=3） | 不適用 | 0.0%（n=3） |
| 旁白題，只用畫面 | 100.0%（n=3） | 0.0%（n=3） | 0.0%（n=3） | 不適用 | 0.0%（n=3） |

![文字 RAG 和影片 RAG 的評估圖](evaluation.png)

### 關鍵差異

- 「插上螢幕線後，旁白說要等幾秒？」答「5秒鐘」，引用 7–14 秒。實際語句在 7.44–10.46 秒，覆蓋 100%，時間 IoU 為 0.43。
- 使用同一句狀態燈追問，保留兩種前文時通過 2/2，關閉前文通過 1/2。16 輪整體測試與這組刻意需要消除指涉歧義的對照分開解讀。
- 旁白題關閉旁白後，仍可能命中正確時間片段 ID。時間與模態一起檢查，才會把缺少聲音證據記為失敗。

### 原始畫格與旁白複核

原始畫格或 ASR 支持 13/13 個有實質答案的回覆。複核使用 `Qwen/Qwen3-VL-2B-Instruct`，與 Homework 2 生成模型相同。此分數衡量模型對原始證據的判斷，搭配上面的可核對時間窗與答案規則使用。

`silent-followup/1` 回答「75%」。文字評審給 0，原始畫格評審給 1。這題的已標註事實是「Charge C2 的初始電量為 75%。」。 [引用畫格](frames/battery-01.jpg)

| 校準題 | 預期 | 實測 |
|---|---:|---:|
| `control_battery_supported` | 1 | 1.0 |
| `control_battery_wrong_value` | 0 | 0.0 |
| `control_keyboard_wrong_colour` | 0 | 0.0 |

樣本僅涵蓋自製商品及三支短影片。畫格複核以片段的代表畫面為主，對連續運動的辨識範圍有限。時間指標評估引用是否落在有證據的位置，答案是否正確另以題庫標準判定。

[逐題 CSV](per_turn.csv) · [RAGAS 及時間評估 JSON](metrics.json) · [多模態複核與畫格清單](multimodal_audit.json) · [重現方法](../README.md)
