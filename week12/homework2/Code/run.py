"""Execute the vision, cache and speech demonstrations with the local agents."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from media import PHOTO_SHA,Workspace
from common import Agent,LLM,MODELS,RUNTIME,dump,read,sha,write

OUTPUT=Path(__file__).resolve().parents[1]/'Output'
PANORAMA=('取得 `blue-marble` 的公開照片，用 split_overlap 製作 left.png 和 right.png，再用 stitch_images 把兩張拼成 panorama.png。'
          '請用 inspect_image 查驗 panorama.png 的尺寸，回覆檔名、尺寸與成功與否。')
POST=('從現有 panorama.png 裁切中央 60%（left、top 都為 0.2，right、bottom 都為 0.8）成 crop.png；'
      '縮成 640 像素寬成 resized.png，把對比調為 1.15 成 contrast.png，標示 Blue Marble 成 poster.png。'
      '請用 describe_scene 看 poster.png 並用 inspect_image 驗證尺寸，回覆檔名、尺寸與畫面主體。')
INSTRUCTIONS=('Image tools work on filenames inside this workspace. Mention outputs only after tools created them. '
              'For camera tasks keep every named output and perform all requested verification calls. '
              'If the user asks about a stitched image or panorama it is normally panorama.png.')


def invoke(model,workspace,question,max_steps=14):
    return Agent(model,workspace.tools(),INSTRUCTIONS,max_steps=max_steps).run(question)


def actions(trace):
    return {r['action'] for r in trace['trace'] if 'error' not in r['observation']}


def copy_artifacts(source,target):
    target.mkdir(parents=True,exist_ok=True)
    for file in source.iterdir():
        if file.is_file() and file.suffix in {'.png','.wav'}:
            copyfile(file,target/file.name)


def run_cached(model,directory,cache,enabled):
    workspace=Workspace(directory)
    version=[sha(Path(__file__)),sha(Path(__file__).with_name('media.py')),sha(Path(__file__).parents[2]/'common.py')]
    key=sha256(dump([PANORAMA,PHOTO_SHA,MODELS['qwen'][:2],version]).encode()).hexdigest()
    entry=cache/key
    started=perf_counter()
    hit=enabled and (entry/'result.json').is_file()
    if hit:
        result=read(entry/'result.json')
        if not (entry/'panorama.png').is_file() or sha(entry/'panorama.png')!=result['output_sha256']:
            hit=False
    if hit:
        copy_artifacts(entry,directory)
        trace=result['trace']
    else:
        trace=invoke(model,workspace,PANORAMA)
        required={'acquire_photo','split_overlap','stitch_images','inspect_image'}
        if not required<=actions(trace) or not trace['final'] or not (directory/'panorama.png').is_file():
            raise RuntimeError(f'Panorama ReAct run did not satisfy tool coverage: {actions(trace)}')
        if enabled:
            entry.mkdir(parents=True,exist_ok=True)
            copy_artifacts(directory,entry)
            write(entry/'result.json',{'trace':trace,'output_sha256':sha(entry/'panorama.png')})
    measured=perf_counter()-started
    source=np.asarray(workspace.image('source.png')).astype('int16')
    stitched=np.asarray(workspace.image('panorama.png')).astype('int16')
    exact=source.shape==stitched.shape and np.array_equal(source,stitched)
    mae=float(np.abs(source-stitched).mean()) if source.shape==stitched.shape else None
    return {'seconds':measured,'cache_hit':hit,'executed_calls':0 if hit else len(trace['trace'])-1,
            'trace':trace,'sha256':sha(directory/'panorama.png'),'exact_pixels':exact,'mae':mae,
            'width':int(stitched.shape[1]),'height':int(stitched.shape[0]),'cache_key':key}


def voice_turn(model,workspace,audio='input.wav'):
    incoming=workspace.speech_to_text(audio)
    answer=invoke(model,workspace,incoming['text'],max_steps=7)
    outgoing=workspace.text_to_speech(answer['answer'][:400],'reply.wav')
    return {'incoming':incoming,'agent':answer,'outgoing':outgoing}


def main():
    model=LLM()
    online=Workspace(OUTPUT/'web_acquisition',online=True)
    acquisition=invoke(model,online,PANORAMA)
    write(OUTPUT/'online.json',acquisition)
    print('Online actions',actions(acquisition),flush=True)
    assert {'acquire_photo','split_overlap','stitch_images','inspect_image'}<=actions(acquisition)
    assert any(s['action']=='acquire_photo' and s['observation'].get('provenance')=='network' for s in acquisition['trace'])
    post=invoke(model,online,POST)
    write(OUTPUT/'postprocessing.json',post)
    print('Postprocess actions',actions(post),flush=True)
    assert {'crop_image','resize_image','adjust_contrast','annotate_image','describe_scene','inspect_image'}<=actions(post)
    crop=online.image('crop.png')
    assert online.image('poster.png').size==(640,round(640*crop.height/crop.width))

    with TemporaryDirectory(dir=RUNTIME,prefix='cache-') as scratch:
        cache=Path(scratch)
        # Same model and image bytes for each condition. Warm requests replay verified output bytes.
        no=run_cached(model,OUTPUT/'cache_disabled',cache,False)
        cold=run_cached(model,OUTPUT/'cache_cold',cache,True)
        warm_cases=[run_cached(model,OUTPUT/f'cache_warm_{i}',cache,True) for i in range(1,4)]
    assert no['exact_pixels'] and cold['exact_pixels'] and all(r['exact_pixels'] for r in warm_cases)
    assert no['sha256']==cold['sha256']==warm_cases[0]['sha256']
    write(OUTPUT/'cache.json',{'question':PANORAMA,'disabled':no,'cold':cold,'warm':warm_cases,
           'warm_median_s':median(r['seconds'] for r in warm_cases),'source':'same verified stored photo bytes'})
    print('Cache validated',round(no['seconds'],3),round(cold['seconds'],3),round(warm_cases[0]['seconds'],4),flush=True)

    speech=Workspace(OUTPUT/'speech')
    copyfile(OUTPUT/'cache_disabled'/'panorama.png',speech.root/'panorama.png')
    prompt='請使用工具查看拼接完成的圖片，告訴我它的寬度和高度。'
    spoken=speech.text_to_speech(prompt,'input.wav')
    turn=voice_turn(model,speech)
    write(OUTPUT/'voice.json',{'fixture':'zh-TW Windows synthesized test speech','spoken_prompt':prompt,
                               'input_audio':spoken,**turn})
    print('Voice test:',turn['incoming']['text'],turn['agent']['answer'],flush=True)
    assert 'inspect_image' in actions(turn['agent']) and '2048' in turn['agent']['answer'] and turn['outgoing']['seconds']>0


if __name__=='__main__':
    main()
