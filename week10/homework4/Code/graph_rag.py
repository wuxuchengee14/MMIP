"""Graph-grounded QA over a curated, source-linked representation of one paper."""
from collections import defaultdict, deque
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import unicodedata

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
CACHE = ROOT / '.runtime'
PAPER = DATA / 'paper.json'
BENCHMARK = DATA / 'benchmark.json'
EMBEDDING = ('BAAI/bge-small-zh-v1.5','7999e1d3359715c523056ef9478215996d62a620')
GENERATOR = ('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554')
METHODS = ('dense','graph_1hop','graph_2hop')
TOP_K = 3
FALLBACK = '提供的論文證據沒有足夠資料回答。'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def normalized(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text).casefold())


def models_path(kind):
    if kind == 'embedding':
        model, sibling, required = EMBEDDING, ROOT.parent/'homework1'/'.runtime'/'bge', ['model.safetensors']
    else:
        model, sibling, required = GENERATOR, ROOT.parent/'homework3'/'.runtime'/'judge', [
            f'model-0000{i}-of-00003.safetensors' for i in range(1,4)]
    override = os.getenv('HW4_'+kind.upper()+'_PATH')
    if override:
        return Path(override)
    target = CACHE/kind
    for directory in (sibling,target):
        if all((directory/f).is_file() for f in required):
            return directory
    import truststore
    from huggingface_hub import snapshot_download
    truststore.inject_into_ssl()
    return Path(snapshot_download(model[0],revision=model[1],local_dir=target,
                                  allow_patterns=['*.json','*.txt','*.jinja',*required]))


def device():
    import torch
    if torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(),4))
        return 'cuda', torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return 'cpu',torch.float32


class PaperGraph:
    def __init__(self):
        source = read(PAPER)
        self.metadata = source['paper']
        self.entities = source['entities']
        self.passages = {card['id']:{**card,'source_url':self.metadata['url']+'#'+card['anchor']}
                         for card in source['passages']}
        if len(self.passages) != len(source['passages']):
            raise ValueError('Duplicate evidence card ID')
        graph = nx.MultiDiGraph()
        for key,(label,kind,*aliases) in self.entities.items():
            graph.add_node(key,label=label,kind=kind,aliases=' / '.join(aliases))
        for card in self.passages.values():
            if not card['relations'] or not card['text'] or not card['anchor']:
                raise ValueError(f"Missing graph provenance for {card['id']}")
            for i,(head,predicate,tail) in enumerate(card['relations'],1):
                if head not in self.entities or tail not in self.entities or head == tail:
                    raise ValueError(f"Unknown or self-linked entity in {card['id']}")
                graph.add_edge(head,tail,key=f"{card['id']}/{i}",predicate=predicate,
                               evidence=card['id'],source_url=card['source_url'])
        self.graph = graph
        self.neighbours = defaultdict(list)
        for head,tail,payload in graph.edges(data=True):
            self.neighbours[head].append((tail,head,payload))
            self.neighbours[tail].append((head,head,payload))
        if any(not self.neighbours[node] for node in graph):
            raise ValueError('A paper entity has no attributed edge')

    def export(self):
        OUTPUT.mkdir(parents=True,exist_ok=True)
        nx.write_graphml(self.graph, OUTPUT/'paper.graphml')
        for filename,header,records in [
            ('nodes.csv',['node','label','kind','aliases'],
                ([key,row['label'],row['kind'],row['aliases']] for key,row in self.graph.nodes(data=True))),
            ('edges.csv',['edge','head','predicate','tail','evidence','source_url'],
                ([key,h,row['predicate'],t,row['evidence'],row['source_url']]
                 for h,t,key,row in self.graph.edges(keys=True,data=True))),
        ]:
            with (OUTPUT/filename).open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(header)
                writer.writerows(records)

    def linked(self, question):
        raw = unicodedata.normalize('NFKC',question).casefold()
        folded = normalized(question)
        found = {}
        for key,(label,_,*aliases) in self.entities.items():
            for alias in [label,*aliases]:
                value = normalized(alias)
                if value.isascii():
                    needle = re.escape(unicodedata.normalize('NFKC',alias).casefold()).replace(r'\ ',r'\s*')
                    # VideoRAG-V may not match the longer variant VideoRAG-VT.
                    match = re.search(r'(?<![a-z0-9-])'+needle+r'(?![a-z0-9-])',raw)
                else:
                    match = value in folded
                if match:
                    found[key]=max(found.get(key,0),len(value))
        return dict(sorted(found.items(),key=lambda item:-item[1])[:7])


class Embedder:
    def __init__(self):
        from transformers import AutoModel,AutoTokenizer
        location = models_path('embedding')
        self.device,_ = device()
        self.model = AutoModel.from_pretrained(location,use_safetensors=True,trust_remote_code=False).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(location,trust_remote_code=False)

    def encode(self,texts,query=False):
        import torch
        from torch.nn.functional import normalize
        prefix = '为这个句子生成表示以用于检索相关文章：' if query else ''
        inputs = self.tokenizer([prefix+t for t in texts],padding=True,truncation=True,max_length=256,
                                return_tensors='pt').to(self.device)
        with torch.inference_mode():
            return normalize(self.model(**inputs).last_hidden_state[:,0].float(),dim=1).cpu().numpy()


class Retriever:
    def __init__(self,paper):
        self.paper = paper
        self.embedder = Embedder()
        self.cards = list(paper.passages)
        self.nodes = list(paper.entities)
        self.card_vectors = self.embedder.encode([f"{card['title']}。{card['text']}" for card in paper.passages.values()])
        self.node_vectors = self.embedder.encode(['、'.join([row[0],*row[2:]]) for row in paper.entities.values()])

    def seed(self,question,embedding):
        explicit = self.paper.linked(question)
        semantics = self.node_vectors@embedding
        if explicit:
            return {node:1.0 if length>=4 else .85 for node,length in explicit.items()},'aliases'
        return {self.nodes[i]:.72-.11*n for n,i in enumerate(np.argsort(-semantics,kind='stable')[:3])},'embedding'

    def expand(self,seeds,dense,depth):
        support = defaultdict(dict)
        for seed,weight in seeds.items():
            queue = deque([(seed,[],{seed},weight)])
            while queue:
                node,trace,visited,score = queue.popleft()
                if len(trace)==depth:
                    continue
                degree = max(1,len(self.paper.neighbours[node]))
                for target,head,payload in self.paper.neighbours[node]:
                    if target in visited:
                        continue
                    card = payload['evidence']
                    edge = {'from':node,'to':target,'predicate':payload['predicate'],'direction':'forward' if node==head else 'reverse',
                            'evidence':card}
                    path = trace+[edge]
                    new_score = score*(.70+.30*max(0.,dense[card]))/(degree**.12)
                    strength = new_score*(1. if len(path)==1 else .82)
                    prior = support[card].get(seed)
                    if prior is None or strength>prior[0]:
                        support[card][seed]=(strength,path)
                    queue.append((target,path,visited|{target},new_score))
        return support

    def rank(self,question,embedding,method,k=TOP_K):
        dense = dict(zip(self.cards,map(float,self.card_vectors@embedding)))
        seed_method = 'none'
        seeds, support = {}, {}
        if method != 'dense':
            seeds,seed_method = self.seed(question,embedding)
            support = self.expand(seeds,dense,1 if method=='graph_1hop' else 2)
        rows=[]
        for card_id,sim in dense.items():
            paths = support.get(card_id,{})
            strength = max((p[0] for p in paths.values()),default=0.)
            score = sim + .16*strength + .025*min(2,max(0,len(paths)-1))
            evidence = [{'seed':seed,'strength':round(value,5),'edges':trace}
                        for seed,(value,trace) in sorted(paths.items(),key=lambda item:-item[1][0])[:2]]
            card = self.paper.passages[card_id]
            rows.append({'id':card_id,'title':card['title'],'section':card['section'],'text':card['text'],
                         'source_url':card['source_url'],'dense_score':sim,'rank_score':score,'paths':evidence})
        return {'seed_method':seed_method,'seeds':seeds,'retrieved':sorted(rows,key=lambda row:-row['rank_score'])[:k]}


class Answerer:
    def __init__(self):
        from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
        self.device,dtype = device()
        location = models_path('generator')
        self.tokenizer = AutoTokenizer.from_pretrained(location,padding_side='left',trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(location,dtype=dtype,use_safetensors=True,
            trust_remote_code=False).eval().to(self.device)
        self.decoding = GenerationConfig(do_sample=False,use_cache=True,max_new_tokens=200,
            eos_token_id=self.model.generation_config.eos_token_id,pad_token_id=self.tokenizer.pad_token_id)

    def generate(self,requests):
        import torch
        instruction = ('你是論文問答助手。僅依所給論文證據回答。逐項回答所有子問句，包括原因和條件。'
            '說清楚各數字對應的設定，保留證據中的適用階段和否定條件。來源只列支持答案的真實證據 ID。若證據不足，請拒答或明說缺失，勿補造。'
            '只回傳完整 JSON，欄位為 answer（字串）、refs（證據 ID 陣列）、insufficient（布林值）。'
            '可答範例：{"answer":"24.5","refs":["證據ID"],"insufficient":false}。'
            '無法答時用 {"answer":"資料不足","refs":[],"insufficient":true}。')
        prompts=[]
        for question,passages in requests:
            body = {'question':question,'evidence':[{key:card[key] for key in ('id','title','section','text')}
                                                      for card in passages]}
            prompts.append(self.tokenizer.apply_chat_template([{'role':'system','content':instruction},
                {'role':'user','content':json.dumps(body,ensure_ascii=False)}],tokenize=False,add_generation_prompt=True))
        inputs=self.tokenizer(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            outputs=self.model.generate(**inputs,generation_config=self.decoding,use_model_defaults=False)
        return self.tokenizer.batch_decode(outputs[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)


def parse(raw,available):
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip())
    try:
        obj = json.loads(cleaned)
        answer,refs,insufficient = obj['answer'],obj['refs'],obj['insufficient']
        valid = isinstance(answer,str) and bool(answer.strip()) and isinstance(refs,list) and type(insufficient) is bool
        if valid and insufficient and not refs:
            return {'answer':FALLBACK,'refs':[],'insufficient':True,'format_ok':True}
        if valid and not insufficient and refs and all(isinstance(item,str) and item in available for item in refs):
            return {'answer':answer.strip(),'refs':list(dict.fromkeys(refs)),'insufficient':False,'format_ok':True}
    except (TypeError,KeyError,ValueError):
        pass
    return {'answer':FALLBACK,'refs':[],'insufficient':True,'format_ok':False}
