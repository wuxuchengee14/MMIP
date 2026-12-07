"""Build the evaluation report, comparison figure and per-turn export."""
import argparse
import csv
from itertools import groupby
import random
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from prepare import FROZEN, OUTPUT, ROOT, digest, read, write


def average(rows,key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return (mean(values),len(values)) if values else (None,0)


def rate(rows,key):
    value, count = average(rows,key)
    return f'{value:.1%}（n={count}）' if count else '不適用'


def paired_interval(on,off,key):
    before = {row['id']:row for row in off}
    items = [(row['dialogue'],row[key]-before[row['id']][key]) for row in on
             if row[key] is not None and before[row['id']][key] is not None]
    groups = [tuple(diff for _,diff in rows) for _,rows in groupby(sorted(items),key=lambda pair:pair[0])]
    if not groups:
        return None
    rng = random.Random(231)
    draws = []
    for _ in range(2000):
        selected = rng.choices(groups,k=len(groups))
        draws.append(sum(map(sum,selected))/sum(map(len,selected)))
    low, high = sorted(draws)[50], sorted(draws)[1950]
    return {'mean':mean(diff for _,diff in items), 'low':low, 'high':high, 'turns':len(items),'dialogues':len(groups)}


def chart(sets,paired_on,paired_off):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
    groups = [
        (axes[0], [('History on',paired_on),('History off',paired_off)],
         [('Context recall','ragas_context_recall'),('Joint success','joint_original')], 'Text RAG · same 24 follow-ups'),
        (axes[1], [(name,[r for r in sets['video_full'] if r['kind']==kind]) for name,kind in [('Visual','visual'),('Audio','audio')]],
         [('Chunk-ID recall','ragas_context_recall'),('tIoU ≥ 0.50','temporal_retrieval_hit'),('Coverage ≥ 0.90','coverage_retrieval_hit')],
         'VideoRAG · retrieval by evidence type'),
    ]
    for axis, rows, metrics, title in groups:
        for i, (label, selected) in enumerate(rows):
            values = [average(selected,key)[0] for _,key in metrics]
            x = [j - .19 + .38*i for j in range(len(metrics))]
            bars = axis.bar(x,[value*100 if value is not None else 0. for value in values],width=.35,
                            color=('#177862','#8ab5a8')[i],label=label)
            axis.bar_label(bars,labels=[f'{value:.0%}' if value is not None else '' for value in values],padding=3,fontsize=9)
        axis.set_xticks(range(len(metrics)),[name for name,_ in metrics])
        axis.set_ylim(0,120)
        axis.set_yticks([0,25,50,75,100])
        axis.set_ylabel('Pass rate (%)')
        axis.set_title(title,fontsize=12,loc='left',fontweight='bold')
        axis.grid(axis='y',alpha=.25)
        axis.set_axisbelow(True)
        axis.spines[['right','top']].set_visible(False)
        axis.legend(loc='upper right',frameon=False,ncol=2,fontsize=8)
    fig.savefig(OUTPUT/'evaluation.png',dpi=160)
    plt.close(fig)


def generate():
    bundle = read(OUTPUT/'metrics.json')
    audit = read(OUTPUT/'multimodal_audit.json')
    if digest(FROZEN) != bundle['frozen_sha256'] or bundle['frozen_sha256'] != audit['frozen_sha256']:
        raise ValueError('Evaluation results do not match the frozen input.')
    sets = bundle['sets']
    paired_off = sets['text_no_history']
    paired_ids = {row['id'] for row in paired_off}
    paired_on = [row for row in sets['text_full'] if row['id'] in paired_ids]
    paired = {key:paired_interval(paired_on,paired_off,key) for key in
              ('joint_original','ragas_context_recall','ragas_faithfulness')}
    write(OUTPUT/'paired_bootstrap.json',paired)
    chart(sets,paired_on,paired_off)

    metrics = ['answer_ok','joint_original','ragas_context_precision','ragas_context_recall','ragas_faithfulness',
               'temporal_retrieval_hit','coverage_retrieval_hit','cited_tiou','cited_coverage','temporal_citation_precision','temporal_joint']
    columns = ['set','id','kind','answerable','question','response','insufficient','format_ok','gold_ids','references',*metrics]
    with (OUTPUT/'per_turn.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        table = csv.DictWriter(stream, columns)
        table.writeheader()
        for name,rows in sets.items():
            for row in rows:
                table.writerow({'set':name,**{key:row.get(key) for key in columns[1:]}})

    lines = ['# Week 10 Homework 3 評估 RAG 系統', '',
        '## 評估資料', '',
        '以 Homework 1、2 已保存的真實模型輸出為輸入，維持原來的題目、候選片段排序和模型答案。'
        'Homework 1 使用獨立測試的 64 輪，另有同一批 24 則追問的關閉歷史對照。'
        'Homework 2 使用 3 支自製操作片、16 輪既有問答、模態對照及兩組指涉相同問句的對照。'
        '輸入快照保留上游檔案的 SHA-256，可核對資料來源。 [評估快照](../Data/frozen_runs.json)', '',
        f"RAGAS 版本為 `{bundle['ragas']}`，語意評審使用 `{bundle['judge'][0]}`，在 `{bundle['gpu'] or bundle['device']}` 本機推論。"
        '模型與受測系統的模型權重不同，同屬 Qwen 家族。'
        ' [RAGAS 論文](https://aclanthology.org/2024.eacl-demo.16/) · '
        f"[語意評審模型](https://huggingface.co/{bundle['judge'][0]}/tree/{bundle['judge'][1]})", '',
        '## 基礎（10 分）文字 RAG', '',
        '- **Context Precision** 使用 RAGAS 的非 LLM 指標及 `ExactMatch`，依檢索排序計算命中正確片段的精度。',
        '- **Context Recall** 使用 RAGAS 的非 LLM 指標及 `ExactMatch`，計算金標片段覆蓋率。Recall 和 Precision 排除無金標的拒答題。',
        '- **Faithfulness** 由 RAGAS 從答案抽取陳述，交由本機 LLM 判斷擷取到的文字是否支持各陳述。'
        '同一題的兩種設定使用相同、由完整對話解析的評估問句。評審輸入包含原答案和實際取回的上下文。'
        '只有提供實質答案的輪次進入 Faithfulness 分母。 [Faithfulness 定義](https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/)',
        '- **聯合通過**沿用上游嚴格規則，要求目標事實、來源引用與格式同時通過。拒答題保留於此分母。', '',
        '| 設定 | RAGAS Precision | RAGAS Recall | RAGAS Faithfulness | 答案與引用聯合通過 |',
        '|---|---:|---:|---:|---:|']
    for label,rows in [('獨立測試',sets['text_full']),('同批追問，保留歷史',paired_on),('同批追問，關閉歷史',paired_off)]:
        values = [rate(rows,key) for key in ('ragas_context_precision','ragas_context_recall','ragas_faithfulness','joint_original')]
        lines.append(f"| {label} | {' | '.join(values)} |")
    delta = paired['joint_original']
    lines += ['', f"同題配對比較的聯合通過差是 **{delta['mean']*100:+.1f} 個百分點**。以 {delta['dialogues']} 段對話為單位做 2,000 次群組 bootstrap，"
        f"95% 區間為 {delta['low']*100:.1f} 至 {delta['high']*100:.1f} 個百分點。 [比較明細](paired_bootstrap.json)", '',
        '### 評審校準與案例', '',
        '| 控制題 | 預期 Faithfulness | 實測 |', '|---|---:|---:|']
    for case in bundle['judge_calibration']:
        lines.append(f"| `{case['name']}` | {case['expected']} | {case['observed']} |")
    unscored = [row for rows in (sets['text_full'],sets['text_no_history']) for row in rows
                if not row['insufficient'] and row['retrieved'] and row['ragas_faithfulness'] is None]
    if unscored:
        lines += ['', f'仍無法取得有效 Faithfulness 評分的 {len(unscored)} 筆答案以缺值標示，'
                       '沒有併入 Faithfulness 平均。片段檢索與聯合通過仍涵蓋原分母。']
    disagreement = next((row for row in paired_off if row['ragas_faithfulness']==1. and not row['joint_original']),None)
    if disagreement:
        lines += ['', f"`{disagreement['id']}` 回答「{disagreement['response']}」，但金標是「{disagreement['reference_answer']}」。"
            f"引用的是 {', '.join(disagreement['references']) or '無引用'}。Faithfulness 可確認陳述有資料支持，仍須配合目標商品及引用判定。"]
    false_negative = next((r for r in sets['text_full'] if r['joint_original'] and r['ragas_faithfulness']==0.),None)
    if false_negative:
        lines += ['', f"`{false_negative['id']}` 回答「{false_negative['response']}」，引用內容記載「{false_negative['reference_answer']}」。"
                      '本題通過答案和引用規則，文字評審給了 0 分，是需要人工核對的個案。']
    lines += ['', '## 進階（10 分）VideoRAG', '',
        '延用 Context Recall 和 Faithfulness，再增加**影片身分、證據時間、模態與引用**檢查。'
        '文字 Faithfulness 使用原系統可見的影片畫面註記與 ASR，依各條件遮罩被關閉的通道。'
        '另用 RAGAS `MultiModalFaithfulness` 交叉核對原片抽出的 JPEG 或原 ASR，避免只依賴畫面註記。'
        '時間窗由實際 MP4 的設備面板狀態及旁白語音區間量得。視覺取樣為 10 fps，音訊按語句標近似開始與結束。'
        ' [影片證據標註](../Data/video_evidence.json) · [成片區間量測](video_boundaries.json) · '
        '[VideoRAG 論文](https://aclanthology.org/2025.findings-acl.1096/)', '',
        '- **時間 IoU** 為預測區間與金標區間的交集除以聯集，0.50 為命中門檻。',
        '- **金標覆蓋率** 為交集除以金標長度，0.90 為命中門檻。對句子較短的影片問答，可以覆蓋完整證據但仍有偏低的時間 IoU。',
        '- **時間聯合通過** 須答對、格式有效、引用來自正確影片及模態，且所有引用都達到 90% 金標覆蓋。'
        '不可回答題要求正常拒答且無引用。', '',
        '| 設定 | 片段 ID Recall | tIoU ≥ .50 召回 | 覆蓋 ≥ .90 召回 | 文字 Faithfulness | 時間聯合通過 |',
        '|---|---:|---:|---:|---:|---:|']
    for label,rows in [('完整影片問答 16 輪',sets['video_full']),('關閉歷史 16 輪',sets['video_no_history']),
                        ('無聲影片題，只用旁白',sets['video_asr_only']),('旁白題，只用畫面',sets['video_visual_only'])]:
        values = [rate(rows,k) for k in ('ragas_context_recall','temporal_retrieval_hit','coverage_retrieval_hit',
                                       'ragas_faithfulness','temporal_joint')]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += ['', '![文字 RAG 和影片 RAG 的評估圖](evaluation.png)', '', '### 關鍵差異', '']
    one = next(r for r in sets['video_full'] if r['id']=='dock-followup/2')
    expected = one['windows'][0]
    cited = next(item for item in one['retrieved'] if item['id'] in one['references'])
    lines += [f"- 「{one['question']}」答「{one['response']}」，引用 {cited['start']}–{cited['end']} 秒。"
                 f"實際語句在 {expected['start']:.2f}–{expected['end']:.2f} 秒，覆蓋 {one['cited_coverage']:.0%}，"
                 f"時間 IoU 為 {one['cited_tiou']:.2f}。",]
    video_on,video_off = sets['video_context_with_history'],sets['video_context_without_history']
    lines += [f"- 使用同一句狀態燈追問，保留兩種前文時通過 {sum(r['temporal_joint'] for r in video_on)}/{len(video_on)}，"
              f"關閉前文通過 {sum(r['temporal_joint'] for r in video_off)}/{len(video_off)}。"
              '16 輪整體測試與這組刻意需要消除指涉歧義的對照分開解讀。',
              '- 旁白題關閉旁白後，仍可能命中正確時間片段 ID。時間與模態一起檢查，才會把缺少聲音證據記為失敗。', '',
              '### 原始畫格與旁白複核', '']
    native = [row for row in audit['rows'] if row['expected'] is None]
    native_valid = [row for row in native if row['scored'] is not None]
    if native_valid:
        lines.append(f"原始畫格或 ASR 支持 {sum(r['scored']==1 for r in native_valid)}/{len(native_valid)} 個有實質答案的回覆。"
                     f"複核使用 `{audit['judge'][0]}`，與 Homework 2 生成模型相同。"
                     '此分數衡量模型對原始證據的判斷，搭配上面的可核對時間窗與答案規則使用。')
    native_by_id = {row['id']:row for row in native_valid}
    discrepancy = next((row for row in sets['video_full'] if row['id'] in native_by_id
                        and row['ragas_faithfulness']==0. and native_by_id[row['id']]['scored']==1.),None)
    if discrepancy:
        proof = next((item for item in native_by_id[discrepancy['id']]['evidence'] if item.startswith('frames/')),None)
        lines += ['', f"`{discrepancy['id']}` 回答「{discrepancy['response']}」。文字評審給 0，原始畫格評審給 1。"
                      f"這題的已標註事實是「{discrepancy['reference_answer']}」。" + (f' [引用畫格]({proof})' if proof else '')]
    lines += ['', '| 校準題 | 預期 | 實測 |', '|---|---:|---:|']
    for row in audit['rows']:
        if row['expected'] is not None:
            lines.append(f"| `{row['id']}` | {row['expected']} | {row['scored']} |")
    lines += ['', '樣本僅涵蓋自製商品及三支短影片。畫格複核以片段的代表畫面為主，對連續運動的辨識範圍有限。'
              '時間指標評估引用是否落在有證據的位置，答案是否正確另以題庫標準判定。', '',
              '[逐題 CSV](per_turn.csv) · [RAGAS 及時間評估 JSON](metrics.json) · [多模態複核與畫格清單](multimodal_audit.json) · '
              '[重現方法](../README.md)']
    (OUTPUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def package():
    target = ROOT/'Week10_Homework3.zip'
    pending = target.with_suffix('.tmp')
    paths = [ROOT/name for name in ('README.md','requirements.txt','run_homework3.ps1','.gitignore')]
    paths += [item for folder in ('AI','Code','Data','Output') for item in (ROOT/folder).rglob('*')
              if item.is_file() and item.suffix not in {'.log','.tmp','.pyc'} and '__pycache__' not in item.parts]
    with ZipFile(pending,'w',ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path,path.relative_to(ROOT).as_posix())
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError('Submission archive could not be verified.')
        print(f'Verified {len(archive.namelist())} files',flush=True)
    pending.replace(target)
    print(target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',action='store_true')
    args=parser.parse_args()
    generate()
    if args.package:
        package()
