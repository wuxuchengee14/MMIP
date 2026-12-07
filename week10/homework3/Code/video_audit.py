"""Score the cited raw video frames and ASR with RAGAS MultiModalFaithfulness."""
import base64
from io import BytesIO
import os
from pathlib import Path
import subprocess

from PIL import Image

from evaluate import run_metrics
from judge import LocalJudge
from prepare import ANNOTATIONS, CACHE, DATA, FROZEN, OUTPUT, digest, read, write
from ragas import SingleTurnSample
from ragas.llms import BaseRagasLLM
from ragas.metrics import MultiModalFaithfulness

VLM = ('Qwen/Qwen3-VL-2B-Instruct','89644892e4d85e24eaac8bacfd4f463576704203')


class FrameJudge(BaseRagasLLM):
    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig
        super().__init__()
        sibling = DATA.parents[1]/'homework2'/'.runtime'/'vlm'
        local = Path(os.environ['HW3_VLM_PATH']) if 'HW3_VLM_PATH' in os.environ else sibling
        if not (local/'model.safetensors').is_file():
            import truststore
            from huggingface_hub import snapshot_download
            truststore.inject_into_ssl()
            local = snapshot_download(VLM[0],revision=VLM[1],local_dir=CACHE/'video_judge',
                                      allow_patterns=['*.json','*.txt','*.jinja','*.safetensors'])
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float32
        if self.device == 'cuda':
            torch.set_num_threads(min(torch.get_num_threads(),4))
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(local,trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(local,dtype=dtype,trust_remote_code=False,
            use_safetensors=True).eval().to(self.device)
        self.configuration = GenerationConfig(do_sample=False, max_new_tokens=72, use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.model.generation_config.pad_token_id)

    def generate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
        import torch
        blocks = []
        for message in prompt.to_messages():
            content = message.content if isinstance(message.content,list) else [{'type':'text','text':message.content}]
            for part in content:
                if part['type']=='image_url':
                    prefix, payload = part['image_url']['url'].split(',',1)
                    if prefix != 'data:image/jpeg;base64':
                        raise ValueError('Frame judge only takes locally extracted JPEG frames.')
                    with Image.open(BytesIO(base64.b64decode(payload))) as frame:
                        blocks.append({'type':'image','image':frame.convert('RGB')})
                else:
                    blocks.append({'type':'text','text':part['text']})
        inputs = self.processor.apply_chat_template([{'role':'user','content':blocks}], tokenize=True,
            return_dict=True,return_tensors='pt',add_generation_prompt=True).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs,generation_config=self.configuration,use_model_defaults=False)
        reply = self.processor.decode(outputs[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        return LocalJudge.wrap(reply,n,stop)

    async def agenerate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
        return self.generate_text(prompt,n,temperature,stop,callbacks)

    def is_finished(self, response):
        return True


def frames():
    import imageio_ffmpeg
    info = read(ANNOTATIONS)
    directory = OUTPUT/'frames'
    directory.mkdir(parents=True,exist_ok=True)
    extracted = {}
    for key,event in info['events'].items():
        window = next(window for window in event['windows'] if window['modality']=='visual')
        timestamp = round((window['start']+window['end'])/2,2)
        source = DATA/'media'/f"{window['video']}.mp4"
        if digest(source) != info['sources_sha256'][window['video']]:
            raise ValueError(f'Video changed after annotation: {source.name}')
        target = directory/f'{key}.jpg'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-ss',str(timestamp),
            '-i',str(source),'-frames:v','1','-vf','scale=544:-2','-q:v','3','-update','1',str(target)],check=True)
        extracted[key] = {'file':f'frames/{key}.jpg','timestamp_s':timestamp,'video':window['video'],'sha256':digest(target)}
    return extracted


def audit():
    extracted = frames()
    rows = read(FROZEN)['sets']['video_full']
    tests = []
    for row in rows:
        if row['insufficient'] or not row['references']:
            continue
        contexts = []
        for result in row['retrieved']:
            if result['id'] not in row['references']:
                continue
            contexts.append(f"Source video ID: {result['video']}; citation starts at {result['start']} seconds.")
            if row['kind'] in {'visual','both'}:
                contexts.append(str(OUTPUT/extracted[result['id']]['file']))
            if row['kind'] in {'audio','both'}:
                transcript = next((line for line in result['text'].splitlines() if line.startswith('旁白：')),'')
                if transcript:
                    contexts.append(transcript)
        sample = SingleTurnSample(response=f"Question: {row['resolved_question']} Short answer: {row['response']}",
                                  retrieved_contexts=contexts)
        tests.append((row['id'],row['kind'],None,sample))

    battery = str(OUTPUT/extracted['battery-01']['file'])
    keyboard = str(OUTPUT/extracted['keyboard-02']['file'])
    tests.extend([
        ('control_battery_supported','visual',1,SingleTurnSample(
            response='The displayed Battery level is 75%.',retrieved_contexts=[battery])),
        ('control_battery_wrong_value','visual',0,SingleTurnSample(
            response='The displayed Battery level is 15%.',retrieved_contexts=[battery])),
        ('control_keyboard_wrong_colour','visual',0,SingleTurnSample(
            response='The displayed Status light is GREEN.',retrieved_contexts=[keyboard])),
    ])

    judge = FrameJudge()
    metric = MultiModalFaithfulness(llm=judge)
    scores = run_metrics([spec[3] for spec in tests],[metric],'raw video frame / ASR',judge)
    report = []
    for (case,kind,expected,sample),result in zip(tests,scores):
        evidence = [f'frames/{Path(item).name}' if item.endswith('.jpg') else item for item in sample.retrieved_contexts]
        score = result[metric.name]
        print(f'{case}: native multimodal={score}',flush=True)
        report.append({'id':case,'kind':kind,'expected':expected,'scored':score,'claim':sample.response,'evidence':evidence})
    write(OUTPUT/'multimodal_audit.json',{'judge':VLM,'device':judge.device,'frozen_sha256':digest(FROZEN),
        'frames':extracted,'rows':report})


if __name__=='__main__':
    audit()
