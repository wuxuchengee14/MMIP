"""Create the GraphRAG report, result tables and submission archive."""
import argparse
import csv
from zipfile import ZIP_DEFLATED,ZipFile

import networkx as nx

from graph_rag import BENCHMARK,METHODS,OUTPUT,PAPER,ROOT,PaperGraph,digest,read

LABELS={'dense':'Dense RAG','graph_1hop':'GraphRAG 1-hop','graph_2hop':'GraphRAG 2-hop'}


def draw(paper,run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    # A readable projection of the central method paths. GraphML contains all edges.
    shown = {
        'internvideo':(-2,1.5,'InternVideo2'),'cosine':(-2,.7,'Cosine similarity'),
        'video_retrieval':(-.65,1.4,'Video retrieval'),'frames':(.7,1.35,'Frames'),
        'generation':(2,1.1,'Answer generation'),'subtitles':(.6,.1,'Subtitles / ASR text'),
        'asr':(-.6,-.15,'Speech recognition'),'whisper':(-2,-.15,'Whisper'),
        'adaptive':(-.6,2.5,'Adaptive selection'),'clustering':(.7,2.60,'k-means++'),
        'centroid':(2,2.6,'Cluster centroid'), 'query':(-2,2.55,'Text question'),
    }
    paths=[('query','video_retrieval'),('video_retrieval','internvideo'),('video_retrieval','cosine'),
           ('video_retrieval','generation'),('video_retrieval','frames'),('frames','generation'),
           ('video_retrieval','subtitles'),('subtitles','generation'),('asr','subtitles'),('whisper','asr'),
           ('adaptive','video_retrieval'),('adaptive','generation'),('adaptive','clustering'),('clustering','centroid')]
    view=nx.DiGraph()
    for head,tail in paths:
        if paper.graph.has_edge(head,tail):
            view.add_edge(head,tail)
        elif paper.graph.has_edge(tail,head):
            view.add_edge(tail,head)
        else:
            raise ValueError(f'Projected edge missing: {head}, {tail}')
    palette={'stage':'#074c47','modality':'#247466','model':'#375b78','technique':'#655275','concept':'#5d6859'}
    figure,axis=plt.subplots(figsize=(12,6.3),constrained_layout=True)
    position={key:(value[0],value[1]) for key,value in shown.items()}
    nx.draw_networkx_edges(view,position,ax=axis,arrows=True,edge_color='#829487',arrowsize=13,
                           connectionstyle='arc3,rad=0.08',min_source_margin=25,min_target_margin=25)
    for node,(x,y,label) in shown.items():
        kind=paper.graph.nodes[node]['kind']
        axis.text(x,y,label,va='center',ha='center',color='white',fontweight='bold',fontsize=10,
                  bbox={'boxstyle':'round,pad=.55','facecolor':palette[kind],'edgecolor':'none'})
    axis.set(xlim=(-2.65,2.7),ylim=(-.70,3.05))
    axis.set_title('VideoRAG method graph',loc='left',fontsize=17,fontweight='bold')
    axis.axis('off')
    figure.savefig(OUTPUT/'graph_overview.png',dpi=150)
    plt.close(figure)

    figure,axis=plt.subplots(figsize=(10,4),constrained_layout=True)
    x=np.arange(3)
    for i,method in enumerate(METHODS):
        result=run['methods'][method]
        values=[result['summary']['retrieval_recall']['value'],result['summary']['joint']['value'],
                result['by_kind']['multi']['joint']['value']]
        bar=axis.bar(x+(i-1)*.25,np.array(values)*100,.23,label=LABELS[method],
                    color=('#8aaba1','#397a72','#194e4a')[i])
        axis.bar_label(bar,labels=[f'{v:.0%}' for v in values],padding=3,fontsize=9)
    axis.set_xticks(x,['Evidence recall @3','Joint success (all 24)','Joint success (8 multi-source)'])
    axis.set(ylim=(0,120),ylabel='Score (%)')
    axis.set_yticks([0,25,50,75,100])
    axis.grid(axis='y',alpha=.22)
    axis.set_axisbelow(True)
    axis.spines[['top','right']].set_visible(False)
    axis.legend(frameon=False,ncol=3,loc='upper right')
    figure.savefig(OUTPUT/'comparison.png',dpi=160)
    plt.close(figure)


def generate():
    run=read(OUTPUT/'evaluation.json')
    if run['paper_sha256']!=digest(PAPER) or run['benchmark_sha256']!=digest(BENCHMARK) or tuple(run['methods'])!=METHODS:
        raise ValueError('The report requires a complete experiment on this version of the paper evidence and benchmark.')
    paper=PaperGraph()
    output=run['methods']
    case_count=len(read(BENCHMARK))
    draw(paper,run)
    with (OUTPUT/'per_question.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['method','id','kind','question','reference_answer','generated_answer','expected_sources',
                         'retrieved','ref_ids','retrieval_recall','answer_ok','refs_cover_all','format_ok','joint'])
        for method,result in output.items():
            for row in result['rows']:
                writer.writerow([method,row['id'],row['kind'],row['question'],row['reference_answer'],row['answer'],
                                 ' '.join(row['sources']),' '.join(r['id'] for r in row['retrieved']), ' '.join(row['refs']),
                                 row['retrieval_recall'],row['answer_ok'],row['refs_cover_all'],row['format_ok'],row['joint']])

    lines=['# Week 10 Homework 4 GraphRAG','','## 論文圖譜（5 分）','',
        f"本作業選擇 Jeong 等人的 *{paper.metadata['title']}*，使用 `{paper.metadata['version']}`。"
         '人工整理方法、資料、模型、指標與結果，圖上的每一條關係都可沿證據 ID 追溯原論文段落或表格。'
        f" [原論文]({paper.metadata['url']}) · [ACL 出版頁]({paper.metadata['publication']})",'',
        f"圖譜包含 **{run['nodes']} 個實體、{run['edges']} 條具類型的有向邊**，關係連回 **{run['passages']} 段**繁中證據，"
        f"形成 {run['weak_components']} 個弱連通分量。 [GraphML](paper.graphml) · [節點表](nodes.csv) · [關係表](edges.csv)",'',
        '![影片方法子圖](graph_overview.png)','','## 問答題庫（5 分）','',
        f"共 **{case_count} 題**。包含 8 題概念事實、6 題表格數值、8 題跨證據綜合和 2 題論文資料不足的拒答對照。"
        '每一題包含參考答案、可接受的關鍵概念及需要引用的證據 ID。'
        '初跑後釐清選幀比較題的問法與否定判分，最後三種方法均重新用同一版題庫比較。 [完整題庫](../Data/benchmark.json)',
        '','## GraphRAG 實作和評估（10 分）','',
        '借用 Microsoft GraphRAG 的 Local Search 思路，在小型論文圖譜內找相關實體，再沿具來源的關係找候選段落。'
        '問題優先比對實體名稱與別名，無明確命中時改用 BGE 找相近實體。圖搜尋可逆向索引邊，路徑保留原關係方向。'
        '依詢問設定走一跳或兩跳，衰減遠距及高連接節點的貢獻，再與文字相似度合併排序。'
        '提供給生成模型的三筆證據皆來自同一份摘要，圖路徑保留在檢索結果供核對。 [GraphRAG Local Search](https://microsoft.github.io/graphrag/query/local_search/)', '',
        f"三個設定共用 Qwen3-4B-Instruct-2507、同一提示、同一組問題，皆取 Top-{run['k']}。"
        f"在 `{run['gpu'] or run['device']}` 上推論。數字和關鍵概念用固定規則評分，引用比較已驗證的 ID。"
        '聯合通過須答案符合概念、格式有效且引用覆蓋全部必要證據；拒答題須有效拒答且無引用。'
        '證據 Recall@3 是可回答題中，每題取回必要證據比例的平均。', '',
        '| 方法 | 證據 Recall@3 | 答案通過 | 引用完整 | 聯合通過 | 批次推論秒／題 |',
        '|---|---:|---:|---:|---:|---:|']
    for method,result in output.items():
        vals = [f"{result['summary'][key]['value']:.1%}" for key in ('retrieval_recall','answer_ok','refs_cover_all')]
        joint=sum(row['joint'] for row in result['rows'])
        lines.append(f"| {LABELS[method]} | {' | '.join(vals)} | {joint}/{case_count} | {result['batch_seconds_per_question']:.2f} |")
    lines.extend(['','![三種方法比較](comparison.png)','','| 題型 | Dense RAG | GraphRAG 1-hop | GraphRAG 2-hop |',
                  '|---|---:|---:|---:|'])
    for kind,label in [('fact','概念事實'),('number','表格數值'),('multi','跨證據'),('unsupported','拒答')]:
        sums = [result['by_kind'][kind]['joint'] for result in output.values()]
        cols = [f"{round(s['value']*s['n'])}/{s['n']}" for s in sums]
        lines.append(f"| {label} | {' | '.join(cols)} |")

    baseline, shallow, graph = (output[name]['rows'] for name in METHODS)
    shallow_wins = [(a,b) for a,b in zip(baseline,shallow) if not a['joint'] and b['joint']]
    shallow_losses = [(a,b) for a,b in zip(baseline,shallow) if a['joint'] and not b['joint']]
    improved = [(a,b) for a,b in zip(baseline,graph) if not a['joint'] and b['joint']]
    regressed = [(a,b) for a,b in zip(baseline,graph) if a['joint'] and not b['joint']]
    graph_only = [(a,b) for a,b in zip(baseline,graph) if a['retrieval_recall'] is not None and
                  b['retrieval_recall']>a['retrieval_recall']]
    lines.extend(['','### 改善與失敗案例','',
                  f"一跳相對 Dense 在 {len(shallow_wins)} 題改善聯合結果，在 {len(shallow_losses)} 題退步。",
                  f"二跳相對 Dense 在 {len(improved)} 題改善聯合結果，在 {len(regressed)} 題退步。"
                  f"有 {len(graph_only)} 題多取回必要證據。以下保留題號、來源及回答，供核對檢索改變與生成結果的關係。",''])
    if shallow_wins:
        a,b = shallow_wins[0]
        lines.append(f"- **{b['id']} 一跳改善**。Dense 答「{a['answer']}」，一跳答「{b['answer']}」。"
                     f"一跳引用 {'、'.join(b['refs']) or '無'}，預期引用 {'、'.join(b['sources'])}。")
    inspected=set()
    for group in (improved,regressed,graph_only):
        for a,b in group[:2]:
            if b['id'] in inspected:
                continue
            inspected.add(b['id'])
            found = lambda row: '、'.join(r['id'] for r in row['retrieved'])
            lines.append(f"- **{b['id']}**「{b['question']}」Dense 取回 {found(a)}，二跳取回 {found(b)}。"
                         f"二跳作答「{b['answer']}」，引用 {'、'.join(b['refs']) or '無'}。"
                         f"預期引用 {'、'.join(b['sources']) or '無'}。")
            missing=set(b['sources'])-{r['id'] for r in a['retrieved']}
            card=next((r for r in b['retrieved'] if r['id'] in missing and r['paths']),None)
            if card:
                trail=card['paths'][0]['edges']
                labels=[paper.entities[trail[0]['from']][0],*[paper.entities[edge['to']][0] for edge in trail]]
                lines.append(f"  圖路徑 {' → '.join(labels)}，最後一條關係連回 {card['id']}。"
                             f" [原文段落]({card['source_url']})")
    if not inspected:
        lines.append('- 此題庫上的 Dense 和二跳取得相同的聯合結果與召回；逐題路徑仍保留供檢查。')
    lines += ['', '本實驗使用一篇論文和小型人工摘要圖譜。關鍵概念判分可重跑，但同義改寫、數值歸屬或額外陳述仍需要人工複核。'
              '本題庫的比較範圍為此篇論文。', '',
              '[逐題 CSV](per_question.csv) · [原始作答與檢索路徑](evaluation.json) · [重現指南](../README.md)']
    (OUTPUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def package():
    files=[ROOT/f for f in ('README.md','requirements.txt','run_homework4.ps1','.gitignore')]
    files.extend(path for folder in ('AI','Code','Data','Output') for path in (ROOT/folder).rglob('*')
                 if path.is_file() and '__pycache__' not in path.parts and path.suffix not in {'.tmp','.log'})
    target=ROOT/'Week10_Homework4.zip'
    temporary=target.with_suffix('.tmp')
    with ZipFile(temporary,'w',ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path,path.relative_to(ROOT).as_posix())
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('Submission archive verification failed.')
        print(f'Verified {len(archive.namelist())} files')
    temporary.replace(target)
    print(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',action='store_true')
    args=parser.parse_args()
    generate()
    if args.package:
        package()
