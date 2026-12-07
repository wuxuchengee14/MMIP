"""Publish the measured results, evidence index, and submission report."""
from hashlib import sha256
import json
import re
import statistics
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from dataset import DATA, ROOT, read, save
from rag import CACHE, EMBED, OUT, PROMPTS, catalog, chunks


def percent(number):
    return f'{100*number:.1f}%'


def range_text(pair):
    return '–'.join(percent(value) for value in pair)


def export_vectors(config):
    items = list(chunks(catalog(),config['size'],config['overlap']))
    texts = [f'{c.title}｜{c.topic}。{c.text}' for c in items]
    identity = sha256(json.dumps([EMBED,texts],ensure_ascii=False).encode()).hexdigest()
    cache_path = CACHE/'indexes'/f"{config['size']}-{config['overlap']}-{identity}.npy"
    packed = OUT/'embedding_index.npz'
    if cache_path.exists():
        matrix = np.load(cache_path,allow_pickle=False)
        np.savez_compressed(packed, vectors=matrix, chunk_ids=[c.id for c in items])
    with np.load(packed,allow_pickle=False) as archive:
        matrix = archive['vectors']
        assert matrix.shape == (len(items),config['dimension'])
        assert archive['chunk_ids'].tolist() == [c.id for c in items]
        assert np.isfinite(matrix).all() and np.allclose(np.linalg.norm(matrix,axis=1),1,atol=2e-5)
    save(OUT/'embedding_index_manifest.json',{'shape':list(matrix.shape),'dtype':str(matrix.dtype),
            'embedding_model':EMBED,'source_documents_sha256':sha256((DATA/'catalog.json').read_bytes()).hexdigest(),
            'vectors_file_sha256':sha256(packed.read_bytes()).hexdigest()})


def compare_chart(grid, prompt, with_context, without_context):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    ax = axes[0]
    for size in sorted({row['size'] for row in grid}):
        for overlap in sorted({row['overlap'] for row in grid}):
            rows = sorted((r for r in grid if r['size']==size and r['overlap']==overlap),key=lambda r:r['k'])
            color = {72:'#426783',104:'#ac6542',152:'#176452'}[size]
            ax.plot([r['k'] for r in rows],[r['mrr'] for r in rows],marker='o' if overlap else '.',linestyle='--' if overlap else '-',
                    color=color,label=f'{size} / {overlap}')
    ax.set(title='Development retrieval',xlabel='Top-K',ylabel='MRR',xticks=[2,4,6],ylim=(0.58,1.03))
    ax.legend(title='Size / overlap',ncols=2,frameon=False,fontsize=7,loc='lower right')
    ax = axes[1]
    ax.bar([p['label'].replace('_',' ') for p in prompt],[100*p['joint'] for p in prompt],color=['#89aaa2','#397d67','#176452'])
    ax.set(title='Development prompts',ylabel='Answer and evidence (%)',ylim=(0,106))
    ax = axes[2]
    ax.bar(['No context','With context'],[100*without_context['joint'],100*with_context['by_kind']['follow_up']['joint']],color=['#aebfb8','#176452'])
    ax.set(title='Held-out follow-ups',ylabel='Answer and evidence (%)',ylim=(0,106))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'comparison.png',dpi=160)
    plt.close(fig)


def main():
    run = read(OUT/'run.json'); config = run['selected']
    grid = read(OUT/'retrieval_grid.json'); prompt = read(OUT/'prompt_comparison.json')
    full, baseline = [read(OUT/f'test_{name}.json') for name in ['with_context','without_context']]
    assert len(grid)==18 and len(prompt)==len(PROMPTS) and config['vectors']>=1000
    assert all(p['n']==run['dev_turns'] for p in prompt) and full['n']==run['test_turns']
    follow = [r for r in full['records'] if r['kind']=='follow_up']
    assert [r['id'] for r in follow] == [r['id'] for r in baseline['records']]
    assert grid[0]['size']==config['size'] and grid[0]['overlap']==config['overlap'] and grid[0]['k']==config['k']
    export_vectors(config)
    compare_chart(grid,prompt,full,baseline)
    rows = ['# Homework 1 多輪對話 RAG', '',
        f"知識庫為 EriXNet 虛構商城的 USB-C 擴充座，涵蓋充電、螢幕、網路、USB、配件、保固、退貨與散熱。共有 **{run['documents']} 份商品文件、{run['sections']:,} 節內容**。自製 QA 有 **32 組四輪對話、{run['qa_turns']} 輪**，開發、測試各 16 組。兩組問到的商品 ID 互斥，但都是同一份可查閱的知識庫。", '',
        f"選定索引包含 **{config['vectors']:,} 筆、每筆 {config['dimension']} 維**的正規化 embedding。投影片上的數量門檻未顯示完整，本作業以至少 1,000 筆為實作目標，附實際向量與逐片段 ID。", '',
        '## 多輪架構', '',
        '文字輸入 → 依最近明示商品重建檢索詞 → BGE 查詢向量 → 依 SKU 限縮、餘弦相似度 Top-K → Qwen 依片段回答 → 驗證引用編號並顯示來源。換型號或商品名時以新商品為準，沒有上下文時從全庫檢索。對話狀態只依使用者訊息更新，避免模型把自己先前的回答當成知識來源。', '',
        '資料缺失時系統回覆資料不足。無效 JSON 或引用編號也會安全降級，原始輸出留在實驗結果。評分時，這類格式失敗不能算成正確拒答。', '',
        '## Chunk Size、Overlap、Top-K', '',
        '固定模型、語料和對話重寫方式，比較 3×2×3 共 18 組。分段單位為字元，同一商品節內盡量在句界切分，Overlap 只影響真的切成多段的節。Recall@K 判斷是否檢索到含完整標準證據句的片段，MRR 衡量第一個正確證據排序。以對話為單位做 1,500 次 bootstrap，使用 MRR 的 95% 區間下界選組，平手依 MRR、召回率和較少的送入片段決定。', '',
        '| Chunk Size | Overlap | Top-K | 向量數 | Recall@K | MRR | MRR 95% 區間 |','|---:|---:|---:|---:|---:|---:|---|']
    rows.extend(f"| {v['size']} | {v['overlap']} | {v['k']} | {v['vectors']:,} | {percent(v['recall'])} | {v['mrr']:.3f} | {range_text(v['mrr_ci'])} |" for v in grid)
    rows += ['',f"選用 **{config['size']} 字元 / Overlap {config['overlap']} / Top-{config['k']}**。最上方的組合分數相近時，選較少的來源與重疊。相同向量數與分數不一定表示兩設定等效，若整節已放入單一 chunk，該節本來就不會出現重疊。", '',
             '## 提示方法', '', '使用同一批開發題、同一索引及 greedy 解碼，比較直接提示、來源檢查步驟與 few-shot。主要指標要求數值及單位、引用證據、JSON 格式都正確，未知題則要求有效拒答。這是題庫內的可重現評分，有語意相近的答案仍以定義好的可辨識單位作檢查。', '',
             '| 提示 | 答案 | 引用或拒答 | 聯合通過 | 聯合通過 95% 區間 | 格式 |','|---|---:|---:|---:|---|---:|']
    rows.extend(f"| {v['label']} | {percent(v['answer_accuracy'])} | {percent(v['reference_accuracy'])} | {percent(v['joint'])} | {range_text(v['joint_ci'])} | {percent(v['format'])} |" for v in prompt)
    rows += ['',f"本作業採用 **{config['prompt']}**。依聯合通過率選擇，若相同依答案、引用及格式分數，再以列表順序選擇。小樣本區間仍可能重疊，結論限本題庫。", '',
             '![檢索、提示與上下文比較](comparison.png)', '',
             '## 獨立測試與上下文消融', '',
             f"完整測試 {full['n']} 輪，答案正確率 **{percent(full['answer_accuracy'])}**，可回答題檢索召回 **{percent(full['retrieval'])}**，答案、引用及格式的聯合通過率 **{percent(full['joint'])}**（95% 區間 {range_text(full['joint_ci'])}）。", '',
             '| 情境 | 輪數 | 聯合通過 |','|---|---:|---:|']
    rows.extend(f"| {kind} | {v['n']} | {percent(v['joint'])} |" for kind,v in full['by_kind'].items())
    rows.extend(['',f"同一批 **{len(follow)} 輪省略商品名稱的追問**，保留歷史時聯合通過率 **{percent(full['by_kind']['follow_up']['joint'])}**，只送當前句時為 **{percent(baseline['joint'])}**。兩條路徑的模型、提示、向量及 Top-K 一致。", '',
                 '### 實際四輪對話', ''])
    groups = {row['dialogue'] for row in full['records']}
    demos = [[row for row in full['records'] if row['dialogue']==name] for name in sorted(groups)]
    demo = max(demos,key=lambda batch:(sum(row['joint'] for row in batch),any(not row['answerable'] for row in batch)))
    for row in demo:
        refs = '、'.join(f"{ref['id']}（{ref['topic']}）" for ref in row['references']) or '無'
        rows += [f"- **{row['question']}** → {row['answer']}",f"  來源 {refs}。檢索商品 {'、'.join(row['scope']) or '未指定'}。"]
    fail = next((r for r in full['records'] if not r['joint']),None)
    if fail:
        rows += ['',f"未通過案例保留在結果中。如 `{fail['id']}` 的問題「{fail['question']}」，回覆為「{fail['answer']}」。其證據檢索、模型原文與各分項可在逐題 JSON 核對。"]
    rows += ['', '## UI 與重現', '',
        '聊天室可以查看目前商品、清除對話、點開答案引用和片段 ID。已展開的引用顯示原文而非模型自行生成的摘要。瀏覽器中的桌面與手機版面見 `chat_desktop.png` 和 `chat_mobile.png`。', '',
        '[逐組檢索 JSON](retrieval_grid.json) · [檢索 CSV](retrieval_grid.csv) · [提示比較](prompt_comparison.json) · [完整測試](test_with_context.json) · [無上下文比較](test_without_context.json) · [實際向量清單](embedding_index_manifest.json) · [操作方式](../README.md)', '',
        '本實驗的商品規格與商業政策皆為合成資料。結果限已知商品的短問答，且檢索依賴型號／商品別名的識別。自動評分檢查目標事實及證據句，沒有逐句審核模型答覆中的所有附加陳述。', '',
        '模型來源：[BGE small 中文](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)']
    (OUT/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    print(f"Report ready. Selected: {config}. Held-out joint accuracy: {percent(full['joint'])}.")


def package():
    required = [OUT/'report.md',OUT/'chat_desktop.png',OUT/'chat_mobile.png',OUT/'browser_check.json',OUT/'embedding_index.npz']
    if not all(p.is_file() for p in required):
        raise FileNotFoundError('Finish the experiment report and browser verification before packaging')
    candidates = [ROOT/'README.md',ROOT/'requirements.txt',ROOT/'run_homework1.ps1']
    for directory in ['AI','Code','Data','Output']:
        candidates += [p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.tmp']
    for path in [ROOT/'README.md',OUT/'report.md']:
        for link in re.findall(r'!?\[[^\]]+\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if '://' not in link:
                assert (path.parent/link).exists(), (path,link)
    output = ROOT/'Week10_Homework1.zip'
    temporary = output.with_suffix('.tmp')
    with ZipFile(temporary,'w',ZIP_DEFLATED) as archive:
        for path in sorted(candidates):
            archive.write(path,'homework1/'+path.relative_to(ROOT).as_posix())
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(output)
    print(f'{len(candidates)} files packaged in {output}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',action='store_true')
    args = parser.parse_args()
    (package if args.package else main)()
