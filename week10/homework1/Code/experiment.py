"""Select settings on development dialogues and run a frozen held-out comparison."""
from collections import Counter
from dataclasses import asdict
import csv
from itertools import product
import random
import re
import statistics
import time
import unicodedata

from dataset import DATA, read, save
from rag import Context, EMBED, Embedder, Generator, Index, KS, LLM, OUT, OVERLAPS, PROMPTS, SIZES, catalog


def cases(split):
    for dialogue in read(DATA/f'{split}_qa.json'):
        history = []
        for turn, item in enumerate(dialogue['turns'], 1):
            yield {**item, 'id':f"{dialogue['id']}/{turn}", 'dialogue':dialogue['id'], 'history':history.copy()}
            history.append(item['question'])


def supports(chunk, gold):
    return chunk.section_id == gold['section_id'] and gold['evidence'] in chunk.text


def ranked_result(hits, gold):
    first = next((rank for rank,(chunk,_) in enumerate(hits,1) if any(supports(chunk,fact) for fact in gold)), None)
    return int(first is not None), (1/first if first else 0.)


def bootstrap(rows, metric):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['dialogue'], []).append(row[metric])
    pool = list(grouped.values())
    rng = random.Random(241)
    samples = []
    for _ in range(1500):
        draw = [rng.choice(pool) for _ in pool]
        samples.append(sum(map(sum, draw))/sum(map(len, draw)))
    samples.sort()
    return [samples[37], samples[1462]]


def vectors(rows, context, embedding, use_context):
    resolved = [context.resolve(row['question'], row['history'] if use_context else ()) for row in rows]
    encoded = embedding.encode([query for query,_ in resolved], query=True)
    return [(query, scope, vector) for (query,scope),vector in zip(resolved,encoded)]


def grid_search(rows, encoded, documents, embedding):
    outcomes = []
    for size, overlap in product(SIZES, OVERLAPS):
        index = Index(embedding, documents, size, overlap)
        for k in KS:
            records = []
            for row,(_,scope,vector) in zip(rows, encoded):
                if not row['answerable']:
                    continue
                hits, elapsed = index.search(vector, scope, k)
                hit, rr = ranked_result(hits, row['gold'])
                records.append({'id':row['id'], 'dialogue':row['dialogue'], 'hit':hit, 'rr':rr,
                                'kind':row['kind'], 'search_ms':elapsed})
            outcomes.append({'size':size,'overlap':overlap,'k':k,'vectors':len(index.items),
                             'dimension':index.vectors.shape[1], 'n':len(records),
                             'recall':statistics.mean(r['hit'] for r in records),
                             'mrr':statistics.mean(r['rr'] for r in records),
                             'recall_ci':bootstrap(records,'hit'), 'mrr_ci':bootstrap(records,'rr'),
                             'follow_up_recall':statistics.mean(r['hit'] for r in records if r['kind']=='follow_up'),
                             'mean_search_ms':statistics.mean(r['search_ms'] for r in records), 'records':records})
        print(f'Indexed size={size}, overlap={overlap}: {len(index.items)} vectors', flush=True)
    # Predeclared ordering. k is a prompt budget, not a tunable reward for larger lists.
    outcomes.sort(key=lambda r:(-r['mrr_ci'][0], -r['mrr'], -r['recall'], r['k'], r['size'], r['overlap']))
    return outcomes


UNITS = {'W':r'w(?:atts?)?|瓦(?:特)?', '台':r'台|臺', 'Gbps':r'gbps|gbit/s',
         '個':r'個|个|具|組|组|孔', '公分':r'公分|釐米|厘米|cm',
         '個月':r'個月|个月|月', '天':r'天|日', '度':r'度|°\s*c|℃'}
NUMERALS = {'1':'一', '2':'[二兩两]', '3':'三', '4':'四', '6':'六', '7':'七', '10':'十',
            '12':'十二', '14':'十四', '18':'十八', '21':'二十一', '24':'二十四', '30':'三十', '36':'三十六'}


def value_present(answer, fact):
    answer = unicodedata.normalize('NFKC',answer).casefold()
    value, unit = fact['value'], fact['unit']
    numeric = rf'(?<![\d.]){re.escape(value)}(?![\d.])'
    chinese = NUMERALS.get(value)
    if chinese:
        numeric += rf'|(?<![零一二兩两三四五六七八九十百千]){chinese}'
    return bool(re.search(rf'(?:{numeric})\s*(?:{UNITS[unit]})(?![a-z])', answer))


def score(row, result, hits):
    gold = row['gold']
    retrieved, rr = ranked_result(hits, gold)
    reference = [{'number':n, **asdict(hits[n-1][0]), 'cosine':hits[n-1][1]} for n in result['refs']]
    if row['answerable']:
        answer_ok = not result['insufficient'] and all(value_present(result['answer'], g) for g in gold)
        refs_ok = all(any(supports(hits[n-1][0], g) for n in result['refs']) for g in gold)
    else:
        answer_ok = result['insufficient']
        refs_ok = result['insufficient'] and not result['refs']
    return {'hit':retrieved,'rr':rr,'answer_ok':bool(answer_ok),'refs_ok':bool(refs_ok),
            'joint':bool(answer_ok and refs_ok and result['format_ok']), 'references':reference}


def evaluate(label, rows, encoded, index, k, generator, method):
    records = []
    for row,(query,scope,vector) in zip(rows,encoded):
        start = time.perf_counter()
        hits, search_ms = index.search(vector,scope,k)
        answer = generator.answer(row['question'],query,hits,method)
        records.append({**row, 'query':query, 'scope':scope, 'retrieved':[{'id':c.id,'section_id':c.section_id,'cosine':s} for c,s in hits],
                        'ms':(time.perf_counter()-start)*1000, 'search_ms':search_ms, **answer, **score(row,answer,hits)})
    counts = Counter(r['kind'] for r in records)
    def average(key, subset=records):
        return statistics.mean(r[key] for r in subset)
    supported = [r for r in records if r['answerable']]
    result = {'label':label,'n':len(records),'answer_accuracy':average('answer_ok'),'reference_accuracy':average('refs_ok'),
              'joint':average('joint'),'joint_ci':bootstrap(records,'joint'),'format':average('format_ok'),
              'retrieval':average('hit',supported) if supported else None, 'mean_ms':average('ms'),
              'by_kind':{key:{'n':n,'joint':average('joint',[r for r in records if r['kind']==key])} for key,n in counts.items()},
              'records':records}
    print(f"{label}: joint={result['joint']:.1%} answer={result['answer_accuracy']:.1%} references={result['reference_accuracy']:.1%}",flush=True)
    return result


def main():
    start = time.perf_counter()
    docs = catalog()
    dev, test = list(cases('dev')), list(cases('test'))
    assert not ({g['doc_id'] for r in dev for g in r['gold']} & {g['doc_id'] for r in test for g in r['gold']})
    context = Context(docs)
    embedding = Embedder()
    dev_encoded = vectors(dev,context,embedding,True)
    outcomes = grid_search(dev,dev_encoded,docs,embedding)
    save(OUT/'retrieval_grid.json',outcomes)
    best = outcomes[0]
    chosen = {key:best[key] for key in ['size','overlap','k','vectors','dimension']}
    index = Index(embedding,docs,best['size'],best['overlap'])
    generator = Generator()
    generator.answer('先暖機。','先暖機。',index.search(dev_encoded[0][2],dev_encoded[0][1],chosen['k'])[0],'direct')
    variants = []
    for method in PROMPTS:
        variants.append(evaluate(method,dev,dev_encoded,index,chosen['k'],generator,method))
        save(OUT/'prompt_comparison.json',variants)
    best_prompt = max(variants,key=lambda v:(v['joint'],v['answer_accuracy'],v['reference_accuracy'],v['format'])); method=best_prompt['label']
    chosen['prompt'] = method
    save(OUT/'selected.json', chosen)
    context_test = vectors(test,context,embedding,True)
    score_full = evaluate('test_with_context',test,context_test,index,chosen['k'],generator,method)
    save(OUT/'test_with_context.json',score_full)
    follow = [r for r in test if r['kind']=='follow_up']
    baseline = evaluate('test_followups_without_context',follow,vectors(follow,context,embedding,False),index,chosen['k'],generator,method)
    save(OUT/'test_without_context.json',baseline)
    frozen = {'documents':len(docs),'sections':sum(len(doc['sections']) for doc in docs),'qa_turns':len(dev)+len(test),
              'dev_turns':len(dev),'test_turns':len(test),'embedding':EMBED,'generator':LLM, 'embedding_device':embedding.device,
              'generator_device':generator.device,'seconds':time.perf_counter()-start,'selected':chosen}
    save(OUT/'run.json',frozen)
    with (OUT/'retrieval_grid.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        columns=['size','overlap','k','vectors','dimension','n','recall','mrr','recall_ci','mrr_ci','follow_up_recall','mean_search_ms']
        writer=csv.DictWriter(stream,columns,extrasaction='ignore');writer.writeheader();writer.writerows(outcomes)


if __name__ == '__main__':
    main()
