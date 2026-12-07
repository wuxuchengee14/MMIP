"""Summarize measured results and package the reproducing files and evidence."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile

from corpus import CORPUS, OUTPUT, ROOT, read
from video_rag import INDEX, MODELS


def ratio(correct, total):
    return f'{correct}/{total}（{correct/total:.1%}）' if total else '無適用題目'


def report():
    results = read(OUTPUT/'evaluation.json')
    index = read(INDEX)
    full = results['full']
    scope = {video['id']: video for video in read(CORPUS)}
    lines = ['# Week 10 Homework 2 多輪對話 VideoRAG', '',
        '## 影片資料與原始素材', '',
        '本專案自行建立 3C 裝置模擬面板，執行按鈕操作並錄製瀏覽器畫面。'
        '語音來源見下表。教材中的裝置和操作數值是為此作業設計的示範。', '',
        '| 影片 | 時長 | 音軌 |', '|---|---:|---|']
    labels = {'synthesized_zh_tw': 'Windows 繁中合成旁白', 'user_supplied_wav': '使用者提供的 WAV 旁白', 'none': '無音軌'}
    for item in index['videos']:
        video = scope[item['id']]
        lines.append(f"| [{video['title']}](../Data/{video['file']}) | {item['duration_seconds']:.1f} 秒 | {labels[video['audio']]} |")
    lines += ['', '## 參考方法與實作', '',
        '參考 Jeong 等人的影片語意檢索、畫格選擇及視覺文字聯合生成，也採用 Luo 等人把聲音與畫面證據對齊的設計。'
        '本作業以短操作影片固定切成 7 秒，分別檢索畫面註記及語音轉錄，再將取回的片段交給視覺語言模型。'
        ' [VideoRAG，ACL 2025](https://aclanthology.org/2025.findings-acl.1096/) · '
        '[Video-RAG，NeurIPS 2025](https://arxiv.org/abs/2411.13093)', '',
        '1. 每段擷取兩張時間對齊的畫格，交給 Qwen3-VL 產生畫面註記。存在音軌的片段交給 Whisper 做中文 ASR。',
        '2. 保留畫面註記中與操作及設備面板有關的內容，再用 BGE 將畫面註記、語音轉錄分開編碼。以餘弦相似度排序，'
        '明確詢問旁白或畫面時優先使用該通道，其他問題取兩個通道分數的最大值。問題與畫面欄位相符時加權。'
        '最近明確提及的裝置決定檢索範圍，下一輪可省略名稱，也可指定另一裝置。問第一步或最後一步時，依時間篩選片段。',
        '3. 取回 Top-2，將時間對齊的片段註記、ASR 及問題交給 Qwen3-VL。畫面型及一般問題也附上第一名片段的原始關鍵畫格。'
        '模型回傳簡短答案及引用編號。'
        '程式檢查編號有效性並產生相應影片時間引用，資料不足時拒答。', '',
        f"共 {len(index['segments'])} 個片段、{sum(len(x['frames']) for x in index['segments'])} 張抽樣畫格、"
        f"{sum(bool(x['transcript']) for x in index['segments'])} 則轉錄，向量每筆 {index['dimensions']} 維。"
        f"索引執行裝置為 `{index['device']}`。", '',
        '## 實測結果', '',
        '基準含四組對話、每組四輪。同一批自製影片用於測試流程，題庫未提供給回答模型。'
        '答案以人工列出的目標詞比對。可回答題須答對、只引用正確片段且 JSON 有效，才計入聯合通過。'
        '資料不足題須有效拒答且無引用。Recall@2 的分母只計可回答題。前兩列比較完整 16 題，'
        '只用旁白時測無聲片的 3 題，只用畫面時測需旁白的 3 題。', '',
        '| 設定 | 答案正確 | 引用正確或適當拒答 | 聯合通過 | Recall@2 | 單輪中位時間 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, label in [('full', '畫面＋旁白＋歷史'), ('no_history', '畫面＋旁白，關閉歷史'),
                        ('asr_only', '只用旁白＋歷史'), ('visual_only', '只用畫面＋歷史')]:
        record = results[name]
        metrics = [ratio(record[key], record['turns']) for key in ('answer_correct', 'reference_correct', 'joint_correct')]
        recall = ratio(record['recall_correct'], record['recall_total'])
        lines.append(f"| {label} | {' | '.join(metrics)} | {recall} | {record['median_seconds']:.2f} 秒 |")
    lines += ['', '### 完整系統分項', '',
        '| 證據需求 | 聯合通過 |', '|---|---:|']
    for kind, title in [('visual', '畫面'), ('audio', '旁白'), ('both', '任一通道均可支持'), ('unsupported', '資料不足')]:
        stats = full['by_kind'][kind]
        lines.append(f"| {title} | {ratio(stats['correct'], stats['total'])} |")
    lines += ['', '### 無聲片與跨輪取用', '']
    for name, mode in [('full', '完整系統'), ('asr_only', '只用旁白')]:
        silent = [row for row in results[name]['results'] if row['reference'] and row['reference'].startswith('battery-')]
        lines.append(f"- Charge C2 無聲片三道可回答題，{mode}聯合通過 {ratio(sum(r['joint'] for r in silent), len(silent))}。")
    if (OUTPUT/'context_demo.json').is_file():
        demo = read(OUTPUT/'context_demo.json')
        lines += ['', f"固定追問「{demo['question']}」，比較兩種前文的結果。", '',
                  '| 前一輪 | 有前文 | 無前文 |', '|---|---|---|']
        for row in demo['rows']:
            responses = []
            for key in ('with_history', 'without_history'):
                response = row[key]
                references = '、'.join(ref['id'] for ref in response['references']) or '無引用'
                text = ' '.join(response['answer'].split())
                responses.append(f'{text}（{references}）')
            lines.append(f"| {row['previous']} | {' | '.join(responses)} |")
        lines += ['', '[同一句追問的逐題結果](context_demo.json)']
    lines += ['', '### 實際對話摘錄', '']
    for key in ('dock-followup', 'silent-followup', 'switch'):
        lines.extend([f'**{key}**', ''])
        for row in full['results']:
            if row['dialogue'] != key:
                continue
            citations = ', '.join(f"[{ref['id']} `0:{ref['start']:02d}–0:{ref['end']:02d}`]"
                                  f"(../Data/{scope[ref['video']]['file']}#t={ref['start']})" for ref in row['references']) or '無引用'
            answer = ' '.join(row['answer'].split())
            lines.append(f"{row['turn']}. {row['question']} → {answer} · {citations}")
        lines.append('')
    failures = [row for row in full['results'] if not row['joint']]
    if failures:
        lines += ['### 未通過題目', '']
        for row in failures:
            ref = ', '.join(item['id'] for item in row['references']) or '無引用'
            answer = ' '.join(row['answer'].split())
            lines.append(f"- {row['dialogue']}/{row['turn']}「{row['question']}」答「{answer}」，引用 {ref}。"
                         f"預期引用 {row['reference'] or '無引用'}，預期答案詞 `{row['terms']}`。")
            if not row['valid_json']:
                lines.append('  模型原文未通過 JSON 欄位驗證，系統因此拒答。原文可查逐題結果的 `raw` 欄位。')
        lines.append('')
    lines += ['## 畫面與結果檔', '',
        '[逐題結果](evaluation.json) · [影片索引](../Data/index/segments.json) · [評估題庫](../Data/benchmark.json) · '
        '[重現方式](../README.md)', '']
    if (OUTPUT/'browser_check.json').exists():
        lines += ['瀏覽器已驗證跨輪問答、時間引用跳轉、無聲片、清空對話和手機版面。 '
                  '[桌面](chat_desktop.png) · [手機](chat_mobile.png) · [驗證結果](browser_check.json)', '']
    lines += ['測試範圍為 3 支 21 秒模擬操作片。短片切窗與別名解析適合這套題材。逐字稿保留模型辨識誤差，'
              '答案通過率也受人工關鍵詞與嚴格引用規則影響。', '', '### 模型版本', '']
    lines.extend(f'- [{repo}](https://huggingface.co/{repo}/tree/{revision})' for repo, revision in MODELS.values())
    (OUTPUT/'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def package():
    expected = ('README.md', 'run_homework2.ps1', 'Output/report.md', 'Output/evaluation.json',
                'Data/index/segments.json', 'Data/index/embeddings.npz', 'Data/videos/dock.mp4',
                'Data/videos/keyboard.mp4', 'Data/videos/battery.mp4')
    for relative in expected:
        if not (ROOT/relative).is_file():
            raise FileNotFoundError(ROOT/relative)
    target = ROOT/'Week10_Homework2.zip'
    staging = target.with_suffix('.tmp')
    with ZipFile(staging, 'w', ZIP_DEFLATED) as archive:
        paths = [ROOT/name for name in ('README.md', 'requirements.txt', 'run_homework2.ps1', '.gitignore')]
        paths += [path for folder in ('AI', 'Code', 'Data', 'Output') for path in (ROOT/folder).rglob('*')
                  if path.is_file() and path.suffix not in {'.tmp', '.pyc', '.log'} and '__pycache__' not in path.parts]
        for path in sorted(paths):
            relative = path.relative_to(ROOT).as_posix()
            archive.write(path, relative)
    with ZipFile(staging) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f'Archive entry failed verification: {bad}')
        print(f'Verified {len(archive.namelist())} files')
    staging.replace(target)
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', action='store_true')
    args = parser.parse_args()
    report()
    if args.package:
        package()
