"""Apply RAGAS to saved responses and extend retrieval scoring to video time."""
import argparse
from importlib.metadata import version
import math
import os
from time import perf_counter

os.environ.setdefault('RAGAS_DO_NOT_TRACK','true')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('LANGSMITH_TRACING','false')

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import ExactMatch, Faithfulness, NonLLMContextPrecisionWithReference, NonLLMContextRecall
from ragas.run_config import RunConfig

from judge import JUDGE, LocalJudge
from prepare import FROZEN, OUTPUT, digest, read, write


def overlap(candidate, window):
    if candidate['video'] != window['video'] or window['modality'] not in candidate['modalities']:
        return 0., 0.
    intersection = max(0., min(candidate['end'], window['end']) - max(candidate['start'], window['start']))
    gold_length = window['end'] - window['start']
    elapsed = candidate['end'] - candidate['start']
    return intersection / (elapsed + gold_length - intersection), intersection / gold_length


def temporal(row):
    retrieved = row['retrieved']
    citations = set(row['references'])
    if not row['answerable']:
        correct = row['insufficient'] and row['format_ok'] and not citations
        return {'temporal_joint': correct, 'temporal_retrieval_hit': None, 'coverage_retrieval_hit': None,
                'cited_tiou': None,'cited_coverage':None, 'temporal_citation_precision': None}

    matches = []
    for item in retrieved:
        overlaps = [overlap(item,window) for window in row['windows']]
        matches.append({'id':item['id'], 'tiou':max((iou for iou,_ in overlaps),default=0.),
                        'coverage':max((coverage for _,coverage in overlaps),default=0.)})
    used = [match for match in matches if match['id'] in citations]
    coverage = max((m['coverage'] for m in used), default=0.)
    precision = sum(m['coverage'] >= .90 for m in used)/len(used) if used else 0.
    return {'cited_tiou': max((m['tiou'] for m in used),default=0.), 'cited_coverage': coverage,
        'temporal_citation_precision': precision, 'temporal_retrieval_hit': any(m['tiou'] >= .50 for m in matches),
        'coverage_retrieval_hit': any(m['coverage'] >= .90 for m in matches), 'temporal_matches': matches,
        'temporal_joint': bool(row['format_ok'] and row['answer_ok'] and precision == 1.)}


def run_metrics(samples, metrics, stage, llm=None, recover=False):
    if not samples:
        return []
    print(f'RAGAS {stage}: {len(samples)} samples', flush=True)
    options = {'llm':llm} if llm is not None else {}
    scores = evaluate(EvaluationDataset(samples=samples), metrics=metrics, raise_exceptions=not recover,
        run_config=RunConfig(timeout=240, max_retries=2, max_workers=24), **options).scores
    return [{key: float(value) if value is not None and math.isfinite(value) else None
             for key,value in score.items()} for score in scores]


def semantic_scores(samples, label, judge):
    scores = run_metrics(samples, [Faithfulness(llm=judge)],label,judge,recover=True)
    missing = [i for i,score in enumerate(scores) if score['faithfulness'] is None]
    if missing:
        # Retry just the unscored inputs with a smaller batch and larger output allowance.
        original_batch = judge.batch_size
        original_limit = judge.configuration.max_new_tokens
        judge.batch_size = 1
        judge.configuration.max_new_tokens = 768
        try:
            retries = run_metrics([samples[i] for i in missing],[Faithfulness(llm=judge)],label+' retry',judge,recover=True)
        finally:
            judge.batch_size = original_batch
            judge.configuration.max_new_tokens = original_limit
        for i,score in zip(missing,retries):
            scores[i] = score
    return scores


def evaluate_retrieval(rows):
    active = [r for r in rows if r['answerable'] and r['retrieved']]
    samples = [SingleTurnSample(retrieved_contexts=[item['id'] for item in row['retrieved']],
        reference_contexts=row['gold_ids']) for row in active]
    p = NonLLMContextPrecisionWithReference(distance_measure=ExactMatch(), threshold=1.)
    r = NonLLMContextRecall(_distance_measure=ExactMatch(), threshold=.999999)
    measured = {row['id']:[score[p.name],score[r.name]] for row,score in zip(active,run_metrics(samples,[p,r],'retrieval'))}
    for row in rows:
        precision, recall = measured.get(row['id'], [0.,0.] if row['answerable'] else [None,None])
        row['ragas_context_precision'] = precision
        row['ragas_context_recall'] = recall


def calibration_cases():
    source = '型號 TT-101 的保固期限是 12 個月。型號 TT-102 的保固期限是 36 個月。'
    return [
        ('supported_same_device', 1, SingleTurnSample(user_input='TT-101 的保固多久？',
            response='TT-101 的保固期限是 12 個月。', retrieved_contexts=[source])),
        ('wrong_value', 0, SingleTurnSample(user_input='TT-101 的保固多久？',
            response='TT-101 的保固期限是 18 個月。', retrieved_contexts=[source])),
        ('wrong_device_attribution', 0, SingleTurnSample(user_input='TT-101 的保固多久？',
            response='TT-101 的保固期限是 36 個月。', retrieved_contexts=[source])),
        ('supported_but_wrong_target', 1, SingleTurnSample(user_input='TT-101 的保固多久？',
            response='TT-102 的保固期限是 36 個月。', retrieved_contexts=[source])),
    ]


def run(batch_size):
    import torch
    start = perf_counter()
    frozen = read(FROZEN)
    judge = LocalJudge(batch_size=batch_size)
    calibration = calibration_cases()
    controls = semantic_scores([item[2] for item in calibration],'judge controls',judge)
    result = {'ragas':version('ragas'), 'transformers':version('transformers'), 'torch':torch.__version__,
              'judge':JUDGE, 'device':judge.device, 'gpu':torch.cuda.get_device_name() if judge.device=='cuda' else None,
              'frozen_sha256':digest(FROZEN), 'judge_calibration': [
                  {'name':name,'expected':target,'observed':score['faithfulness'], 'sample':sample.to_dict()}
                  for (name,target,sample),score in zip(calibration,controls)], 'sets':{}}

    scores_by_input = {}
    for name, rows in frozen['sets'].items():
        evaluate_retrieval(rows)
        active = {row['id'] for row in rows if not row['insufficient'] and row['retrieved']}
        def case_key(row):
            return (row['resolved_question'],row['response'],tuple(item['text'] for item in row['retrieved']))
        unique = dict.fromkeys(case_key(row) for row in rows if row['id'] in active and case_key(row) not in scores_by_input)
        samples = [SingleTurnSample(user_input=question,response=response,retrieved_contexts=list(evidence))
                   for question,response,evidence in unique]
        results = semantic_scores(samples,name+' semantic',judge)
        scores_by_input.update((key, score['faithfulness']) for key,score in zip(unique,results))
        for row in rows:
            row['ragas_faithfulness'] = scores_by_input.get(case_key(row)) if row['id'] in active else None
            if name.startswith('video_'):
                row.update(temporal(row))
        result['sets'][name] = rows
        result['judge_prompts'] = judge.call_count
        result['elapsed_seconds'] = round(perf_counter()-start,2)
        write(OUTPUT/'metrics.json',result)
        print(f'{name}: {len(rows)} turns, {len(active)} substantive answers, local prompts so far {judge.call_count}',flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size',type=int,default=16)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 24:
        parser.error('batch-size needs to be 1–24')
    run(args.batch_size)
