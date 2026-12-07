"""Connect RAGAS prompts to a batched local Transformers judge."""
import asyncio
import os
from pathlib import Path

from langchain_core.outputs import Generation, LLMResult
from ragas.llms import BaseRagasLLM

from prepare import CACHE

JUDGE = ('Qwen/Qwen3-4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554')
OUTPUT_RULE = ('\n\nEvaluate only the final input, after the examples. Return one complete JSON object in the exact '
               'requested schema. Never invent extra statements from the context. Keep each explanation within one '
               'short sentence and include all required fields. Do not output any markdown or commentary.')


class LocalJudge(BaseRagasLLM):
    def __init__(self, batch_size=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        super().__init__()
        local = CACHE/'judge'
        if os.environ.get('HW3_JUDGE_PATH'):
            local = Path(os.environ['HW3_JUDGE_PATH'])
        elif not (local/'model-00003-of-00003.safetensors').is_file():
            import truststore
            from huggingface_hub import snapshot_download
            truststore.inject_into_ssl()
            local = Path(snapshot_download(JUDGE[0], revision=JUDGE[1], local_dir=local,
                allow_patterns=['*.json','*.txt','*.jinja','*.safetensors']))

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float32
        if self.device == 'cuda':
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(local, dtype=dtype,
             use_safetensors=True, trust_remote_code=False).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(local, padding_side='left', trust_remote_code=False)
        self.configuration = GenerationConfig(do_sample=False, max_new_tokens=384, use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id, pad_token_id=self.tokenizer.pad_token_id)
        self.batch_size = batch_size
        self.pending = []
        self.drain_task = None
        self.call_count = 0

    def infer(self, prompts):
        import torch
        strings = [self.tokenizer.apply_chat_template([{'role':'user','content':p+OUTPUT_RULE}], tokenize=False,
                   add_generation_prompt=True) for p in prompts]
        inputs = self.tokenizer(strings, padding=True, return_tensors='pt', add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, generation_config=self.configuration, use_model_defaults=False)
        self.call_count += len(prompts)
        return self.tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    @staticmethod
    def wrap(text, n, stop):
        for delimiter in stop or ():
            if delimiter in text:
                text = text.split(delimiter, 1)[0]
        return LLMResult(generations=[[Generation(text=text.strip()) for _ in range(n)]])

    def generate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
        return self.wrap(self.infer([prompt.to_string()])[0], n, stop)

    async def agenerate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
        loop = asyncio.get_running_loop()
        completion = loop.create_future()
        self.pending.append((prompt.to_string(), completion))
        if self.drain_task is None:
            self.drain_task = loop.create_task(self.drain())
        return self.wrap(await completion, n, stop)

    async def drain(self):
        try:
            while self.pending:
                await asyncio.sleep(0.025)
                batch, self.pending = self.pending[:self.batch_size], self.pending[self.batch_size:]
                try:
                    replies = self.infer([prompt for prompt, _ in batch])
                except Exception as error:
                    for _, future in batch:
                        if not future.done():
                            future.set_exception(error)
                else:
                    for reply, (_, future) in zip(replies, batch):
                        if not future.done():
                            future.set_result(reply)
        finally:
            self.drain_task = None

    def is_finished(self, response):
        return True  # RAGAS validates the full JSON; an exhausted decode is checked by its parser.
