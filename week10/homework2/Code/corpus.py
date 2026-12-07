"""Original demo recordings and the manifest read by the indexer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import wave

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
CACHE = ROOT / '.runtime'
CORPUS = DATA / 'corpus.json'
SECONDS = 7

DEMO = [
    dict(id='dock', title='Dock D4 擴充座 · 外接螢幕', aliases=['擴充座', 'Dock D4', 'D4'],
         actions=['Connect host', 'Connect HDMI', 'Check resolution'],
         states=[['Host port', 'USB-C'], ['Display output', 'HDMI 2'], ['Resolution', '2560 × 1440']],
         narration=['外接螢幕以前，電源至少需要六十瓦。', '插上螢幕線後，請等待五秒鐘。',
                    '確認設定前，請把螢幕切換為延伸模式。']),
    dict(id='keyboard', title='Key Mini 鍵盤 · 藍牙配對', aliases=['鍵盤', 'Key Mini'],
         actions=['Select channel', 'Enter pairing mode', 'Connect device'],
         states=[['Bluetooth channel', 'CH 2'], ['Status light', 'BLUE / BLINKING'],
                 ['Connected device', 'Key Mini']],
         narration=['這次示範使用第二組藍牙頻道。', '開始配對時，配對鍵需要長按三秒。',
                    '選取裝置後，鍵盤就可以開始輸入。']),
    dict(id='battery', title='Charge C2 行動電源 · 低電流模式', aliases=['行動電源', '低電流模式', 'Charge C2', 'C2'],
         actions=['Check charge', 'Enable low-current mode', 'Connect accessory'],
         states=[['Battery level', '75%'], ['Status light', 'GREEN'], ['Output port', 'USB-A']],
         narration=[]),
]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def ffmpeg(arguments, capture=False):
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', *arguments],
                          check=True, capture_output=capture)


def synthesize(script, directory):
    write(directory / 'narration.json', script)
    subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                    str(ROOT / 'Code' / 'narrate.ps1'), str(directory)], check=True)


def record_page(browser, demo, directory):
    import base64
    context = browser.new_context(viewport={'width': 960, 'height': 540},
                                  record_video_dir=directory, record_video_size={'width': 960, 'height': 540})
    try:
        page = context.new_page()
        page.goto((ROOT / 'Code' / 'templates' / 'bench.html').as_uri() + '#' +
                  base64.b64encode(json.dumps(demo, ensure_ascii=True).encode()).decode())
        page.locator('#step-0').wait_for()
        started = time.monotonic()
        for n in range(len(demo['actions'])):
            target = page.locator(f'#step-{n}')
            target.scroll_into_view_if_needed()
            box = target.bounding_box()
            page.mouse.move(box['x'] + box['width']*0.77, box['y'] + box['height']/2, steps=12)
            target.click()
            page.locator('#value').filter(has_text=demo['states'][n][1]).wait_for()
            time.sleep(max(0, started + (n+1)*SECONDS - time.monotonic()))
        video = page.video
    finally:
        context.close()
    return video.path()


def mux(raw, narration, source, target, demo_id):
    duration = 3 * SECONDS
    args = ['-y', '-i', str(raw)]
    if narration:
        for n in range(len(narration)):
            clip = source / f'{demo_id}-{n+1}.wav'
            if not clip.is_file():
                raise FileNotFoundError(f'缺少旁白：{clip}')
            args += ['-i', str(clip)]
        filters = [f'[{n+1}:a]aresample=24000,aformat=channel_layouts=mono,'
                   f'atrim=duration={SECONDS-.55},adelay={350+n*SECONDS*1000}:all=1[a{n}]' for n in range(3)]
        filters += ['[a0][a1][a2]amix=inputs=3:duration=longest:normalize=0,apad[a]']
        args += ['-filter_complex', ';'.join(filters), '-map', '0:v:0', '-map', '[a]', '-c:a', 'aac', '-b:a', '64k']
    else:
        args += ['-map', '0:v:0', '-an']
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp.mp4')
    ffmpeg([*args, '-t', str(duration), '-c:v', 'libx264', '-crf', '22', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(tmp)])
    tmp.replace(target)


def validate_voice(directory):
    for demo in DEMO:
        for n in range(len(demo['narration'])):
            path = directory / f"{demo['id']}-{n+1}.wav"
            with wave.open(str(path), 'rb') as recording:
                duration = recording.getnframes() / recording.getframerate()
            if not 0 < duration <= SECONDS-.55:
                raise ValueError(f'旁白長度需要介於 0 至 {SECONDS-.55:.2f} 秒：{path}')


def build(voice_directory=None, browser_channel='msedge'):
    from playwright.sync_api import sync_playwright

    if voice_directory is not None:
        validate_voice(voice_directory)
    (DATA / 'videos').mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='mmip-videos-') as scratch:
        work = Path(scratch)
        if voice_directory is None:
            synthesize({f"{demo['id']}-{n+1}": line for demo in DEMO
                        for n, line in enumerate(demo['narration'])}, work)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=browser_channel)
            try:
                for demo in DEMO:
                    path = work / f"{demo['id']}.mp4"
                    print(f"Recording {demo['title']}", flush=True)
                    capture = record_page(browser, demo, work)
                    mux(capture, demo['narration'], voice_directory or work, path, demo['id'])
            finally:
                browser.close()
        for demo in DEMO:
            filename = f"{demo['id']}.mp4"
            destination = DATA / 'videos' / filename
            staged = destination.with_suffix('.tmp.mp4')
            staged.write_bytes((work / filename).read_bytes())
            staged.replace(destination)
    write(CORPUS, [dict(id=d['id'], title=d['title'], aliases=d['aliases'], file=f"videos/{d['id']}.mp4",
                        audio=('user_supplied_wav' if voice_directory else 'synthesized_zh_tw')
                        if d['narration'] else 'none', segment_seconds=SECONDS, duration_seconds=3*SECONDS)
                   for d in DEMO])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice-dir', type=Path, help='Replace the reference TTS with your own six WAV clips')
    parser.add_argument('--browser-channel', default=os.environ.get('HW2_CHROMIUM_CHANNEL', 'msedge'))
    args = parser.parse_args()
    build(args.voice_dir, args.browser_channel)
