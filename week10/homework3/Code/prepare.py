"""Freeze the actual Homework 1/2 runs and their judgment inputs."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
CACHE = ROOT / '.runtime'
FROZEN = DATA / 'frozen_runs.json'
ANNOTATIONS = DATA / 'video_evidence.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def text_rows(load):
    selected = load('homework1/Output/selected.json')
    catalogue = load('homework1/Data/catalog.json')
    cases = load('homework1/Data/test_qa.json')
    full = load('homework1/Output/test_with_context.json')['records']
    baseline = load('homework1/Output/test_without_context.json')['records']
    gold = {f"{dialogue['id']}/{i}": turn for dialogue in cases for i, turn in enumerate(dialogue['turns'], 1)}
    if len(full) != len(gold) or set(gold) != {row['id'] for row in full}:
        raise ValueError('The Homework 1 run does not cover the held-out questions.')
    full_by_id = {row['id']: row for row in full}
    if {row['id'] for row in baseline} != {r['id'] for r in full if r['kind'] == 'follow_up'}:
        raise ValueError('The Homework 1 context comparison is not paired.')

    chapters = {}
    for document in catalogue:
        for section in document['sections']:
            # The selected HW1 experiment keeps each section in one chunk. A
            # different segmentation needs the actual HW1 chunk reconstruction.
            if len(section['text']) > selected['size']:
                raise ValueError(f"Section {section['id']} must be split to match the source index.")
            chapters[f"{section['id']}:0"] = {'id': f"{section['id']}:0", 'doc': document['id'],
                 'text': f"{document['title']}｜{section['topic']}。{section['text']}", 'raw': section['text']}
    if len(chapters) != selected['vectors']:
        raise ValueError('The reconstructed index has a different chunk count.')

    def adapt(rows):
        adapted = []
        for existing in rows:
            row_id = existing['id']
            reference = gold[row_id]
            if any(existing[k] != reference[k] for k in ('question', 'gold', 'kind', 'answerable')):
                raise ValueError(f'Ground truth differs from the saved result at {row_id}.')
            canonical = full_by_id[row_id]
            targets = [f"{fact['section_id']}:0" for fact in reference['gold']]
            for fact, target in zip(reference['gold'], targets):
                if fact['evidence'] not in chapters[target]['raw']:
                    raise ValueError(f'{target} does not contain its gold evidence.')
            retrieved = [chapters[item['id']] for item in existing['retrieved']]
            references = [item['id'] for item in existing['references']]
            if not set(references) <= {item['id'] for item in retrieved}:
                raise ValueError(f'{row_id} cites an unavailable result.')
            if any(c['text'] != chapters[c['id']]['raw'] for c in existing['references']):
                raise ValueError(f'{row_id} cited content changed.')
            adapted.append({'id': row_id, 'dialogue': existing['dialogue'], 'question': existing['question'],
                'resolved_question': canonical['query'], 'kind': existing['kind'], 'answerable': reference['answerable'],
                'reference_answer': ' '.join(f"{g['doc_id']}：{g['evidence']}" for g in reference['gold']),
                'gold_ids': targets, 'retrieved': [{k:v for k,v in item.items() if k!='raw'} for item in retrieved],
                'references': references, 'response': existing['answer'], 'insufficient': existing['insufficient'],
                'format_ok': existing['format_ok'], 'answer_ok': existing['answer_ok'], 'joint_original': existing['joint']})
        return adapted

    return {'text_full': adapt(full), 'text_no_history': adapt(baseline)}, selected


def video_rows(source, load, annotations):
    media = load('homework2/Data/corpus.json')
    index = load('homework2/Data/index/segments.json')
    benchmark = load('homework2/Data/benchmark.json')
    variants = load('homework2/Output/evaluation.json')
    disambiguation = load('homework2/Output/context_demo.json')
    segments = {segment['id']: segment for segment in index['segments']}
    videos = {video['id']: video for video in media}
    actual = {video['id']: video['sha256'] for video in index['videos']}
    if actual != annotations['sources_sha256']:
        raise ValueError('Video bytes changed. Re-annotate temporal evidence against the new recordings before preparing.')
    (DATA/'media').mkdir(parents=True, exist_ok=True)
    for item in videos.values():
        upstream = source/'homework2'/'Data'/item['file']
        if digest(upstream) != actual[item['id']]:
            raise ValueError(f"Actual video differs from indexed evidence: {upstream}")
        copyfile(upstream, DATA/'media'/upstream.name)

    gold = {(d['id'], i): t for d in benchmark for i,t in enumerate(d['turns'], 1)}
    ref_by_case = {(r['dialogue'], r['turn']):r for r in variants['full']['results']}
    if len(variants['full']['results']) != len(gold) or set(gold) != set(ref_by_case):
        raise ValueError('The Homework 2 run does not cover the benchmark.')

    def adapt(result, key, question, mode, canonical_scope, reference, kind):
        event = annotations['events'].get(reference)
        modalities = {'full': ('audio','visual'), 'asr_only': ('audio',), 'visual_only': ('visual',)}[mode]
        evidence = []
        for item in result['retrieved']:
            segment = segments[item['id']]
            for name in ('start','end','video'):
                if segment[name] != item[name]:
                    raise ValueError(f"Saved retrieval {item['id']} changed in {key}")
            if item['transcript'] != segment['transcript'] or item['caption'] != segment['visual_evidence']:
                raise ValueError(f"Saved text evidence {item['id']} changed in {key}")
            snippet, provided = [], []
            for modality, field, caption in [('visual','visual_evidence','畫面'), ('audio','transcript','旁白')]:
                if modality in modalities and segment[field]:
                    snippet.append(f'{caption}：{segment[field]}')
                    provided.append(modality)
            evidence.append({'id': item['id'], 'video': item['video'], 'start': item['start'], 'end': item['end'],
                'modalities': provided, 'text': f"{videos[item['video']]['title']}。" + '\n'.join(snippet)})
        citations = [r['id'] for r in result['references']]
        if not set(citations) <= {item['id'] for item in evidence}:
            raise ValueError(f'{key} cites an unavailable result.')
        return {'id': key, 'dialogue': key.rsplit('/',1)[0], 'question': question, 'kind': kind,
                'resolved_question': f"影片 {'、'.join(videos[s]['title'] for s in canonical_scope)}。{question}"
                    if canonical_scope else question, 'answerable': bool(event), 'gold_ids': [reference] if event else [],
                'reference_answer': event['facts'][kind] if event else '',
                'windows': [w for w in event['windows'] if w['modality'] == kind or kind=='both'] if event else [],
                'retrieved': evidence, 'references': citations, 'response': result['answer'], 'raw': result['raw'],
                'insufficient': result['insufficient'], 'format_ok': result['valid_json'],
                'answer_ok': result['answer_ok'], 'joint_original': result['joint'], 'mode': mode}

    datasets = {}
    for name, variant in variants.items():
        rows = []
        for result in variant['results']:
            key = result['dialogue'], result['turn']
            target = gold[key]
            if any(result[k] != target[k] for k in ('question','reference','kind','terms')):
                raise ValueError(f'{key} no longer matches the Homework 2 benchmark.')
            sample = adapt(result, f'{key[0]}/{key[1]}', target['question'],variant['mode'],
                           ref_by_case[key]['scope'],target['reference'],target['kind'])
            rows.append(sample)
        datasets[f'video_{name}'] = rows
    for tag in ('with_history','without_history'):
        datasets[f'video_context_{tag}'] = [adapt(row[tag], f'disambiguation/{i}', disambiguation['question'],
            'full', row['with_history']['scope'], row['expected'], 'visual') for i,row in enumerate(disambiguation['rows'], 1)]
    return datasets


def prepare(source):
    manifest = {}
    def load(relative):
        path = source/relative
        manifest[relative] = digest(path)
        return read(path)

    text, selected = text_rows(load)
    video = video_rows(source, load, read(ANNOTATIONS))
    manifest['homework3/Data/video_evidence.json'] = digest(ANNOTATIONS)
    write(FROZEN, {'inputs_sha256': manifest, 'homework1_settings': selected, 'sets': {**text, **video}})
    print('Frozen ' + ', '.join(f'{name}={len(rows)}' for name,rows in {**text, **video}.items()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent)
    prepare(parser.parse_args().source)
