from pathlib import Path
import os, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'text': ('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554','week10_homework/homework3/.runtime/judge'),
    'vision': ('Qwen/Qwen3-VL-2B-Instruct','89644892e4d85e24eaac8bacfd4f463576704203','week10_homework/homework2/.runtime/vlm'),
    'reader': ('microsoft/Phi-4-mini-instruct','cfbefacb99257ffa30c83adab238a50856ac3083','week12_homework/.runtime/phi')
}
torch.set_num_threads(4)

def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

class Engine:
    def __init__(self,key):
        repo,revision,local=SOURCES[key]
        path=Path(os.getenv('MMIP_'+key.upper(),ROOT.parent/local))
        if not (path/'config.json').exists():
            from huggingface_hub import snapshot_download
            path=snapshot_download(repo,revision=revision,allow_patterns=['*.json','*.txt','*.jinja','*.model','*.safetensors'])
        self.visual=key=='vision'
        self.proc=(AutoProcessor if self.visual else AutoTokenizer).from_pretrained(path)
        self.tok=self.proc.tokenizer if self.visual else self.proc
        self.tok.padding_side='left'
        cls=Qwen3VLForConditionalGeneration if self.visual else AutoModelForCausalLM
        self.model=cls.from_pretrained(path,dtype=torch.bfloat16,use_safetensors=True).eval().to('cuda')
        if self.visual and not os.getenv("MMIP_NATIVE_CONV"):
            # Each input block is exactly one kernel wide in all three directions.
            patch=self.model.model.visual.patch_embed
            conv=patch.proj
            assert conv.kernel_size==conv.stride and conv.groups==1 and not any(conv.padding)
            def project(x):
                return torch.nn.functional.linear(x.reshape(-1,conv.weight[0].numel()).to(conv.weight.dtype),
                                                  conv.weight.flatten(1),conv.bias)
            patch.forward=project
        self.config=GenerationConfig(do_sample=False,pad_token_id=self.tok.pad_token_id,
                                     eos_token_id=self.model.generation_config.eos_token_id)
    @torch.inference_mode()
    def ask(self,system,questions,images=None,limit=12):
        prompts=[]
        for q in questions:
            content=[dict(type='image'),dict(type='text',text=q)] if self.visual else q
            prompts.append(self.proc.apply_chat_template([dict(role='system',content=system),
                dict(role='user',content=content)],tokenize=False,add_generation_prompt=True))
        x=(self.proc(text=prompts,images=images,padding=True,return_tensors='pt') if self.visual
           else self.proc(prompts,padding=True,return_tensors='pt',add_special_tokens=False)).to('cuda')
        y=self.model.generate(**x,generation_config=self.config,use_model_defaults=False,max_new_tokens=limit)
        out=y[:,x.input_ids.shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(out,skip_special_tokens=True)]
