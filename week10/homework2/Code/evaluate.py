"""Run repeatable answer, temporal reference and modality checks."""
import argparse
from collections import Counter
from statistics import median
import unicodedata

from corpus import DATA, OUTPUT, read, write
from video_rag import VideoRAG


def normalize(text):
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold() if not char.isspace())


def score(turn, result):
    expected = turn['reference']
    if expected is None:
        correct = result['insufficient'] and result['valid_json'] and not result['references']
        return {'answer_ok': correct, 'reference_ok': correct, 'recall': None, 'joint': correct}
    answer = normalize(result['answer'])
    correct = not result['insufficient'] and all(any(normalize(term) in answer for term in alternatives)
                                                  for alternatives in turn['terms'])
    cited = [ref['id'] for ref in result['references']]
    reference = cited == [expected]
    return {'answer_ok': correct, 'reference_ok': reference, 'recall': expected in [h['id'] for h in result['retrieved']],
            'joint': correct and reference and result['valid_json']}


def evaluate(engine, benchmark, name, mode, use_history, cached, eligible):
    records = []
    for conversation in benchmark:
        history = []
        for number, turn in enumerate(conversation['turns'], 1):
            if eligible(turn):
                context = tuple(history) if use_history else ()
                key = (turn['question'], context, mode)
                if key not in cached:
                    cached[key] = engine.answer(turn['question'], context, mode=mode)
                result = cached[key]
                row = {'dialogue': conversation['id'], 'turn': number, **turn, **result, **score(turn, result)}
                print(f"{name} {conversation['id']}/{number} joint={row['joint']} {row['answer']} "
                      f"{[ref['id'] for ref in row['references']]} {row['latency_s']}s", flush=True)
                records.append(row)
            history.append(turn['question'])
    support = [row for row in records if row['recall'] is not None]
    per_kind = Counter(row['kind'] for row in records if row['joint'])
    return {'mode': mode, 'with_history': use_history, 'turns': len(records), 'joint_correct': sum(r['joint'] for r in records),
            'answer_correct': sum(r['answer_ok'] for r in records), 'reference_correct': sum(r['reference_ok'] for r in records),
            'recall_correct': sum(r['recall'] for r in support), 'recall_total': len(support),
            'median_seconds': round(median(r['latency_s'] for r in records), 3),
            'by_kind': {kind: {'correct': per_kind[kind], 'total': total}
                        for kind, total in Counter(r['kind'] for r in records).items()}, 'results': records}


def context_demo(engine):
    question = '那狀態燈是什麼顏色？'
    contexts = [('我在看 Key Mini 鍵盤的藍牙配對示範。', 'keyboard-02', ['藍', 'blue']),
                ('我在看 Charge C2 行動電源的低電流模式示範。', 'battery-02', ['綠', 'green'])]
    no_history = engine.answer(question)
    rows = []
    for previous, expected, terms in contexts:
        had_history = engine.answer(question, [previous])
        target = {'reference': expected, 'terms': [terms]}
        rows.append({'previous': previous, 'expected': expected,
                     'with_history': {**had_history, **score(target, had_history)},
                     'without_history': {**no_history, **score(target, no_history)}})
        print(f"context {expected}: {had_history['answer']} / {no_history['answer']}", flush=True)
    write(OUTPUT/'context_demo.json', {'question': question, 'rows': rows})


def main(context_only=False):
    benchmark = read(DATA/'benchmark.json')
    engine = VideoRAG()
    if context_only:
        context_demo(engine)
        return
    prime = benchmark[0]['turns'][0]['question']
    smoke = engine.answer(prime)
    print(f"Model warm-up valid_json={smoke['valid_json']}", flush=True)
    result, cached = {}, {}
    rows = [('full', 'full', True, lambda turn: True), ('no_history', 'full', False, lambda turn: True),
            ('asr_only', 'asr_only', True, lambda turn: (turn['reference'] or '').startswith('battery-')),
            ('visual_only', 'visual_only', True, lambda turn: turn['kind'] == 'audio')]
    for name, mode, history, eligible in rows:
        result[name] = evaluate(engine, benchmark, name, mode, history, cached, eligible)
        write(OUTPUT/'evaluation.json', result)
    context_demo(engine)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context-only', action='store_true')
    main(parser.parse_args().context_only)
