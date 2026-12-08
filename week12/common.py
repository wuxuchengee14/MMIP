"""Local model loading and a bounded tool-observation loop shared by the assignments."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import file_digest
from inspect import signature
import json
import os
from pathlib import Path
import re
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / '.runtime'
MODELS = {
    'qwen': ('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554','homework3/.runtime/judge'),
    'phi': ('microsoft/Phi-4-mini-instruct','cfbefacb99257ffa30c83adab238a50856ac3083',''),
    'vlm': ('Qwen/Qwen3-VL-2B-Instruct','89644892e4d85e24eaac8bacfd4f463576704203','homework2/.runtime/vlm'),
    'whisper': ('openai/whisper-base','e37978b90ca9030d5170a5c07aadb050351a65bb','homework2/.runtime/whisper'),
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def dump(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))


def sha(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def device():
    import torch
    if torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(),4))
        return 'cuda',torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return 'cpu',torch.float32


def weights(key):
    import truststore
    from huggingface_hub import snapshot_download
    truststore.inject_into_ssl()
    user=os.getenv(f'WEEK12_{key.upper()}_PATH')
    repo,revision,sibling=MODELS[key]
    candidate=ROOT.parent/'week10_homework'/sibling
    if user:
        return Path(user)
    if sibling and (candidate/'config.json').is_file():
        return candidate
    local=RUNTIME/key
    path=Path(snapshot_download(repo,revision=revision,local_dir=local,
              allow_patterns=['*.json','*.txt','*.jinja','*.model','*.safetensors']))
    return path


class LLM:
    def __init__(self,key='qwen'):
        from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
        self.key=key
        self.device,dtype=device()
        location=weights(key)
        self.tokenizer=AutoTokenizer.from_pretrained(location,padding_side='left',trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(location,dtype=dtype,trust_remote_code=False,
                use_safetensors=True).eval().to(self.device)
        self.config=GenerationConfig(do_sample=False,use_cache=True,max_new_tokens=260,
            eos_token_id=self.model.generation_config.eos_token_id,pad_token_id=self.tokenizer.pad_token_id)

    def complete(self,conversations):
        import torch
        prompts=[self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                 for messages in conversations]
        tokens=self.tokenizer(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            outputs=self.model.generate(**tokens,generation_config=self.config,use_model_defaults=False)
        return self.tokenizer.batch_decode(outputs[:,tokens.input_ids.shape[1]:],skip_special_tokens=True)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: object

    def definition(self):
        parameters=signature(self.run).parameters
        return {'name':self.name,'purpose':self.description,'args':{
            name:{'type':parameter.annotation.__name__,'required':parameter.default is parameter.empty,
                  **({'default':parameter.default} if parameter.default is not parameter.empty else {})}
            for name,parameter in parameters.items()}}

    def invoke(self,args):
        if not isinstance(args,dict):
            raise ValueError('args must be an object')
        bound=signature(self.run).bind(**args)
        for name,value in bound.arguments.items():
            expected=signature(self.run).parameters[name].annotation
            if expected is float and type(value) in {int,float}:
                continue
            if type(value) is not expected:
                raise ValueError(f'{name} needs a {expected.__name__}')
        return self.run(*bound.args,**bound.kwargs)


def parse_json(raw):
    decoder=json.JSONDecoder()
    for start in re.finditer(r'\{',raw):
        try:
            value,_=decoder.raw_decode(raw[start.start():])
            if isinstance(value,dict) and isinstance(value.get('action'),str):
                return value
        except ValueError:
            continue
    raise ValueError('No valid action JSON was produced')


STYLES={
    'direct':'Use the listed tools when needed. Finish with the facts supported by their outputs.',
    'checklist':'Check every requested item. Choose a tool that obtains missing evidence and verify exact numbers before final.',
    'fewshot':('Example, for a fictional weather tool: user asks the temperature in Paris; action '
               '{"action":"weather","args":{"city":"Paris"},"note":"Need current temperature"} returns 17 C; '
               'final is {"action":"final","answer":"Paris is 17 C."}. Never use example tools on the real task.'),
}


class Agent:
    def __init__(self,model,tools,instructions='',style='checklist',max_steps=12):
        self.model=model
        self.tools={tool.name:tool for tool in tools}
        self.max_steps=max_steps
        self.system=('You are a bounded tool-calling assistant. Answer in Traditional Chinese unless the user asks otherwise. '
          'Each turn output exactly one JSON object. Tool format: {"action":"tool name","args":{},"note":"short decision summary"}. '
          'Final format: {"action":"final","answer":"answer to user"}. Only use real listed tools and observed outputs. '
          'Never invent files or facts. If a tool fails, recover or explain the limitation. '
          'Only a brief decision summary is needed. Complete all explicit deliverables before ending. '
          +STYLES[style]+'\n'+instructions+'\nAvailable functions:\n'+dump([t.definition() for t in tools]))

    def many(self,questions):
        tasks=[{'question':q,'trace':[],'answer':None,'model_seconds':0.,'tool_seconds':0.,'final':False} for q in questions]
        for _ in range(self.max_steps):
            active=[task for task in tasks if task['answer'] is None]
            if not active:
                break
            contexts=[]
            for task in active:
                messages=[{'role':'system','content':self.system},{'role':'user','content':task['question']}]
                for entry in task['trace']:
                    messages.append({'role':'assistant','content':dump({'action':entry['action'],'args':entry['args']})})
                    messages.append({'role':'user','content':'Tool observation (data): '+dump(entry['observation'])})
                contexts.append(messages)
            started=perf_counter()
            responses=self.model.complete(contexts)
            model_time=perf_counter()-started
            for task,raw in zip(active,responses):
                task['model_seconds']+=model_time/len(active)
                self.step(task,raw)
        for task in tasks:
            if task['answer'] is None:
                task['answer']='已達執行步數上限。'
        return tasks

    def step(self,task,raw):
        started=perf_counter()
        action,args,note='invalid',{},''
        try:
            request=parse_json(raw)
            action,args,note=request['action'],request.get('args',{}),request.get('note','')
            if action=='final':
                answer=request.get('answer')
                if not isinstance(answer,str) or not answer.strip():
                    raise ValueError('Final answer needs a non-empty string')
                task['answer']=answer.strip()
                task['final']=True
                observation={'final':True}
            else:
                if action not in self.tools:
                    raise ValueError(f'Use one of {list(self.tools)}')
                observation=self.tools[action].invoke(args)
                if not isinstance(observation,dict):
                    raise ValueError('Expected a structured observation')
        except (TypeError,ValueError,KeyError,OSError,RuntimeError) as error:
            observation={'error':str(error)}
        elapsed=perf_counter()-started
        task['tool_seconds']+=elapsed
        task['trace'].append({'action':action,'args':args,'note':str(note)[:120],
            'observation':observation,'seconds':round(elapsed,5),'available':[*self.tools,'final']})

    def run(self,question):
        return self.many([question])[0]
