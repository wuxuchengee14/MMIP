"""Build the three concise reports and a single reproducible delivery archive."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

from common import ROOT,read


def text(path,lines):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def hw1():
    output=ROOT/'homework1'/'Output'; matrix=read(output/'experiment.json')
    if len(matrix)!=6 or any(len(v['results'])!=4 for v in matrix.values()):
        raise ValueError('Homework 1 requires six complete configurations')
    lines=['# Homework 1 LLM AI Agent','','## 五個函式與任務','',
        '| 函式 | 用途 |','|---|---|',
        '| `lookup_product` | 依 SKU 查商品及單價。 |','| `check_stock` | 查庫存。 |',
        '| `quote_cart` | 依件數算商品小計、運費與總額。 |',
        '| `track_order` | 查配送狀態和送達日期。 |','| `check_return` | 查模擬訂單的退貨資格與截止日。 |','',
        '任務一試算兩件 D4 的含運價格，需查商品、庫存及報價。任務二確認 R104 的物流與退貨資格，需查配送與截止日。'
        '每項任務準備兩個問法。配送狀態與日期均為這個情境的模擬資料。 [五個函式回傳截圖](tool_returns.png)','',
        '## 模型與提示比較','',
        '兩個模型為本機 Qwen3-4B-Instruct-2507、Phi-4-mini-instruct。對每個模型測直接指令、檢查清單與 Few-shot。',
        '通過要求各案例成功呼叫所有必要函式，且答案包括正確內容。模型使用相同工具及四個問題。'
        '耗時為同一設定的四個問題批次測完所需的時間。','','| 設定 | 通過 | 耗時 |','|---|---:|---:|']
    for key,val in matrix.items():
        lines.append(f"| `{key}` | {sum(row['passed'] for row in val['results'])}/4 | {val['seconds']:.2f} 秒 |")
    for key,val in matrix.items():
        for row in val['results']:
            if not row['passed']:
                lines.extend(['',f"`{key}` 的 `{row['id']}` 沒通過。模型答「{row['answer']}」。"
                    '在 R104 案例，`check_return` 的 `eligible` 為 true，基準日是 2026-12-07，截止日是 2026-12-09。'
                    '模型呼叫了正確工具，輸出仍須核對資格與日期是否前後一致。'])
    example=matrix['qwen-checklist']['results'][0]
    lines.extend(['','## ReAct 範例','',f"提問「{example['question']}」",''])
    for i,step in enumerate(example['trace'],1):
        if step['action']=='final':
            lines.append(f"{i}. 回答使用者「{example['answer']}」。")
        else:
            lines.append(f"{i}. 呼叫 `{step['action']}`，參數 `{step['args']}`，觀察 `{step['observation']}`。")
    lines.extend(['','逐步紀錄包含已選函式、參數、觀察值和答覆，示範觀察如何進入下一輪。'
        ' [六組原始紀錄](experiment.json) · [實驗截圖](agent_evidence.png) · [ReAct 原論文](https://arxiv.org/abs/2210.03629)'])
    text(output/'report.md',lines)


def hw2():
    output=ROOT/'homework2'/'Output';cache=read(output/'cache.json');online=read(output/'online.json')
    post=read(output/'postprocessing.json');voice=read(output/'voice.json')
    original=next(s['observation'] for s in online['trace'] if s['action']=='acquire_photo' and 'error' not in s['observation'])
    stitch=next(s['observation'] for s in online['trace'] if s['action']=='stitch_images' and 'error' not in s['observation'])
    vision=next(s['observation'] for s in post['trace'] if s['action']=='describe_scene' and 'error' not in s['observation'])
    lines=['# Homework 2 多模態 AI Agent','','## 八個影像 Function','',
        '| 函式 | 用途 |','|---|---|',
        '| `inspect_image` | 檢查圖檔尺寸、模式、亮度與雜湊。 |',
        '| `split_overlap` | 建立左右兩張有重疊區的影像。 |',
        '| `stitch_images` | 用 SIFT 配對及位移一致性估計兩圖對齊，融合重疊區。 |',
        '| `crop_image` | 以正規化範圍裁切。 |','| `resize_image` | 保留長寬比縮放。 |',
        '| `adjust_contrast` | 調整對比。 |','| `annotate_image` | 在圖上加入短標籤。 |',
        '| `describe_scene` | 用 Qwen3-VL 讀取原始畫面並回報主體。 |','',
        '第九個 `acquire_photo` 透過 HTTPS 取得 NASA 公開照片並核對雜湊。'
        '本次線上示範用 NASA 官方 JPEG，快取對照使用同一份已下載的 Wikimedia NASA 圖檔，以固定資料避免網路時間干擾。'
        ' [NASA 原始說明](https://science.nasa.gov/resource/blue-marble/) · [對照照片](https://commons.wikimedia.org/wiki/File:NASA_Earth_America_2002.jpg)', '',
        '## 取得影像、拼接與後處理','',
        f"實際網路取得 {original['width']} × {original['height']} 圖片。SIFT 路徑得到 {stitch['inliers']} 組位移內點，"
        f"拼接大小 {stitch['width']} × {stitch['height']}，重疊區的平均絕對像素誤差 {stitch['mean_overlap_abs_error']:.4f}。"
        '輸入是同一張照片的兩張平移重疊裁切，對齊方式適用於平移型拼接。',
        f"後處理完成裁切、縮放、對比及標示。視覺模型回傳「{vision['caption']}」。"
        ' [影像工具回傳截圖](image_function_returns.png) · [拼接前後截圖](image_stitching.png) · [線上執行](online.json) · [後處理](postprocessing.json)', '',
        '## 相同問題的快取對照','',
        '| 條件 | 耗時 | 輸出像素 |','|---|---:|---|',
        f"| 關閉快取 | {cache['disabled']['seconds']:.4f} 秒 | 與原圖一致 |",
        f"| 冷快取 | {cache['cold']['seconds']:.4f} 秒 | 與原圖一致 |",
        f"| 暖快取，3 次中位數 | {cache['warm_median_s']:.4f} 秒 | 與原圖一致 |",'',
        '快取索引包括相同提問、圖檔雜湊、模型版本與程式雜湊。暖快取直接復原先前已驗證的檔案與結果，沒有重新執行模型或函式。'
        f"三個條件的拼接成品雜湊相同，平均絕對像素誤差皆為 {cache['disabled']['mae']:.1f}。 [逐次結果](cache.json)",'',
        '## 語音對話','',
        '第十個 `text_to_speech` 使用 Windows 繁中語音產生 WAV，第十一個 `speech_to_text` 使用 Whisper base。'
        '實測合成的語音題目交給 Whisper 轉寫，再交給 Agent 呼叫影像函式，最後合成答覆。',
        f"辨識「{voice['incoming']['text']}」，回答「{voice['agent']['answer']}」。"
        ' [音訊與工具紀錄](voice.json) · [提問 WAV](speech/input.wav) · [回覆 WAV](speech/reply.wav) · [語音介面測試](voice_browser.png)']
    text(output/'report.md',lines)


def hw3():
    output=ROOT/'homework3'/'Output'; seam=read(output/'seam.json');preview=read(output/'preview.json');custom=read(output/'custom.json')
    if not all(t['check']['passed'] for t in (seam,preview,custom)):
        raise ValueError('Homework 3 requires the two skill runs and the generated-code run to pass')
    lines=['# Homework 3 更全能的 AI Agent','','## 兩個 Agent Skills','',
        '| Skill | 用途與實測 |','|---|---|',
        '| [review-panorama-seam](../Skills/review-panorama-seam/SKILL.md) | 依重疊圖對齊拼接並檢查接縫與大小。生成的 `reviewed.png` 與原圖像素一致。 |',
        '| [prepare-image-preview](../Skills/prepare-image-preview/SKILL.md) | 執行對比及預覽尺寸驗證。實際產生 480 × 480 的 `preview.png`。 |','',
        '兩個 Skill 皆由開源 Hugging Face smolagents 1.22.0 的 `ToolCallingAgent` 動態讀取及實測，作答模型為本機 Qwen3-4B。'
        ' [格式規格](https://agentskills.io/specification) · [開源 Agent](https://huggingface.co/docs/smolagents/en/reference/agents) · '
        '[拼接 trace](seam.json) · [預覽 trace](preview.json) · [三種結果的畫面](skill_results.png)','',
        '## 自行撰寫程式處理不支援的任務','',
        '自訂任務須處理 `B > max(R,G) + 28` 的像素，符合條件者改為 RGB(255,0,160)，其餘像素保留。'
        'Agent 讀完兩份 Skill 後選擇新程式動作，將自行生成的 Python 交給受限 AST 解譯器。'
        '解譯器支援有限的變數指定、RGB 通道、比較、加減與著色操作。檔案由受控影像工具讀寫。',
        f"獨立 NumPy 公式逐像素比對通過，符合條件的像素數為 **{custom['check']['affected_pixels']:,}**。"
        ' [Agent 寫的程式](custom/generated_filter.py) · [輸出圖](custom/filter.png)','',
        '## 展開 ReAct 的選擇','',
        '每一步的決策紀錄包含 2 個 Skill、11 個函式、1 個自寫程式選項與最後回覆。以下列出實際選擇與可核對的觀察。','']
    for s in custom['trace']:
        obs=s['observation'] or {}
        if s['action'].startswith('skill_'):
            evidence='讀取 '+obs.get('name','未完成')
        elif s['action']=='run_image_code':
            evidence=obs.get('error',f"執行 {obs.get('program')}，產出 {obs.get('file')}")
        elif s['action']=='inspect_image':
            evidence=f"觀察 {obs.get('width')} × {obs.get('height')}"
        else:
            evidence=str(obs.get('answer',obs))
        lines.append(f"{s['step']}. `{s['action']}` · {evidence}")
    lines += ['', '[逐步選項、函式參數與結果](custom.json) · [ReAct 截圖](react_trace.png)']
    text(output/'report.md',lines)


def package():
    target=ROOT/'Week12_Agent_Homework.zip';temporary=target.with_suffix('.tmp')
    ignore={'.runtime','__pycache__','.git','cache_warm_2','cache_warm_3'}
    with ZipFile(temporary,'w',ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob('*')):
            relative=path.relative_to(ROOT)
            if not path.is_file() or ignore.intersection(relative.parts) or path.suffix in {'.zip','.tmp','.log','.pyc'}:
                continue
            if relative.parts[:2]==('homework2','Output') and len(relative.parts)==4 and relative.parts[2] in {
                'cache_disabled','cache_cold','cache_warm_1'} and relative.name!='panorama.png':
                continue
            archive.write(path,relative.as_posix())
    with ZipFile(temporary) as archive:
        if archive.testzip() or not {'homework1/Output/report.md','homework2/Output/report.md','homework3/Output/report.md'}<=set(archive.namelist()):
            raise ValueError('Submission archive failed verification')
        print(f'Validated {len(archive.namelist())} files.',flush=True)
    temporary.replace(target)
    print(target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package',action='store_true')
    args=parser.parse_args()
    hw1();hw2();hw3()
    if args.package:
        package()
