"""Run the fixed benchmark and retrieve a citation trace for the interactive CLI."""
import argparse
import json
import re
from statistics import mean
from time import perf_counter
import networkx as nx

from graph_rag import (BENCHMARK, EMBEDDING, GENERATOR, METHODS, OUTPUT, PAPER, TOP_K, Answerer,
                       PaperGraph, Retriever, digest, normalized, parse, read, write)


def expected_in(answer, alternatives):
    for term in alternatives:
        val = normalized(term)
        pattern = re.escape(val)
        if val[0].isdigit():
            pattern = r'(?<![0-9.])'+pattern+r'(?![0-9.])'
        if re.search(pattern,answer):
            return True
    return False


def evaluate_case(case,retrieval,raw):
    candidates={card['id'] for card in retrieval['retrieved']}
    gold=set(case['sources'])
    response=parse(raw,candidates)
    refs=set(response['refs'])
    if gold:
        answer_text = normalized(response['answer'])
        concepts = [expected_in(answer_text,group) for group in case['concepts']]
        contradicted = expected_in(answer_text,case.get('contradictions',[]))
        answer_ok = not response['insufficient'] and all(concepts) and not contradicted
        ref_ok = gold <= refs
        recall = len(candidates&gold)/len(gold)
        reference_precision = len(refs&gold)/len(refs) if refs else 0.
    else:
        concepts = []
        contradicted = False
        answer_ok = response['insufficient']
        ref_ok = not refs and response['insufficient']
        recall,reference_precision = None,None
    return {**case,'reference_answer':case['answer'],**retrieval,**response,'raw':raw,'concepts_found':concepts,
            'answer_ok':answer_ok,'contradicted':contradicted,'refs_cover_all':ref_ok,'retrieval_recall':recall,'reference_precision':reference_precision,
            'joint':answer_ok and ref_ok and response['format_ok']}


def summary(rows):
    return {key:{'value':mean(values),'n':len(values)} for key in
            ('answer_ok','refs_cover_all','retrieval_recall','reference_precision','format_ok','joint')
            if (values := [r[key] for r in rows if r[key] is not None])}


def validate_cases(cases,paper):
    if len(cases)<20 or len(cases)!=len({c['id'] for c in cases}):
        raise ValueError('At least 20 independent question IDs are required.')
    if len(cases)!=len({normalized(c['question']) for c in cases}):
        raise ValueError('Questions must be unique.')
    for case in cases:
        expected = case['kind']!='unsupported'
        if (not case['question'] or not case['answer'] or bool(case['sources'])!=expected
            or bool(case['concepts'])!=expected or not set(case['sources'])<=set(paper.passages)
            or len(case['sources'])!=len(set(case['sources'])) or len(case['sources'])>TOP_K):
            raise ValueError(f"Malformed benchmark row {case['id']}")
        if any(not group or any(not term for term in group) for group in case['concepts']):
            raise ValueError(f"Missing expected terms in {case['id']}")


def run(batch_size,question=None,method='graph_1hop'):
    import torch
    paper = PaperGraph()
    paper.export()
    retriever,answerer = Retriever(paper),Answerer()
    if question:
        ranking = retriever.rank(question,retriever.embedder.encode([question],query=True)[0],method)
        generated=answerer.generate([(question,ranking['retrieved'])])[0]
        print(json.dumps({**parse(generated,{row['id'] for row in ranking['retrieved']}),**ranking},ensure_ascii=False,indent=2))
        return
    cases = read(BENCHMARK)
    validate_cases(cases,paper)
    queries = [c['question'] for c in cases]
    embeddings = retriever.embedder.encode(queries,query=True)
    answerer.generate([(queries[0],retriever.rank(queries[0],embeddings[0],'dense')['retrieved'])])
    results = {'paper_sha256':digest(PAPER),'benchmark_sha256':digest(BENCHMARK),
        'nodes':paper.graph.number_of_nodes(),'edges':paper.graph.number_of_edges(),
        'weak_components':nx.number_weakly_connected_components(paper.graph),'passages':len(paper.passages),'k':TOP_K,
        'models':{'embedding':EMBEDDING,'generation':GENERATOR},'device':answerer.device,
        'gpu':torch.cuda.get_device_name() if answerer.device=='cuda' else None,'methods':{}}
    for variant in METHODS:
        start=perf_counter()
        rankings=[retriever.rank(q,e,variant) for q,e in zip(queries,embeddings)]
        retrieval_ms=(perf_counter()-start)*1000/len(cases)
        predictions=[]
        start=perf_counter()
        for first in range(0,len(cases),batch_size):
            prompts=[(q,r['retrieved']) for q,r in zip(queries[first:first+batch_size],rankings[first:first+batch_size])]
            predictions.extend(answerer.generate(prompts))
        seconds=(perf_counter()-start)/len(cases)
        rows=[evaluate_case(case,ranking,raw) for case,ranking,raw in zip(cases,rankings,predictions)]
        results['methods'][variant]={'retrieval_ms_mean':retrieval_ms,'batch_seconds_per_question':seconds,
             'summary':summary(rows),'by_kind':{kind:summary([r for r in rows if r['kind']==kind])
                                               for kind in dict.fromkeys(c['kind'] for c in cases)},'rows':rows}
        for row in rows:
            print(f"{variant} {row['id']} {row['joint']} retrieved {[r['id'] for r in row['retrieved']]} "
                  f"cited {row['refs']} | {row['answer']}",flush=True)
        write(OUTPUT/'evaluation.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size',type=int,default=8,choices=range(1,17),metavar='1–16')
    parser.add_argument('--question')
    parser.add_argument('--method',choices=METHODS,default='graph_1hop')
    args=parser.parse_args()
    run(args.batch_size,args.question,args.method)
