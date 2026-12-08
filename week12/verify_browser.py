"""Capture evidence screenshots and exercise voice conversation in Edge."""
import argparse
from pathlib import Path
import sys

from playwright.sync_api import expect,sync_playwright

from common import ROOT,RUNTIME,write
sys.path.insert(0,str(ROOT/'homework2'/'Code'))
from media import Workspace


def verify(port):
    base=f'http://127.0.0.1:{port}'
    out=lambda n:ROOT/f'homework{n}'/'Output'
    microphone=out(2)/'speech'/'input.wav'
    scratch=Workspace(RUNTIME/'browser_test')
    scratch.text_to_speech('那寬度是多少？','followup.wav')
    import wave
    with wave.open(str(microphone),'rb') as sample:
        seconds=sample.getnframes()/sample.getframerate()
    errors=[]
    checks={}
    with sync_playwright() as p:
        launch=['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',
                f'--use-file-for-fake-audio-capture={microphone}']
        browser=p.chromium.launch(channel='msedge',args=launch)
        context=browser.new_context(viewport={'width':1250,'height':880},permissions=['microphone'])
        page=context.new_page()
        page.on('pageerror',lambda err:errors.append(str(err)))
        page.goto(base+'/homework/1')
        expect(page.locator('#tool-returns .card')).to_have_count(5)
        expect(page.locator('tbody tr')).to_have_count(6)
        page.locator('#tool-returns').screenshot(path=out(1)/'tool_returns.png')
        page.screenshot(path=out(1)/'agent_evidence.png',full_page=True)
        checks['homework1']={'five_actual_returns':True,'six_experiment_rows':True}

        page.goto(base+'/homework/2')
        expect(page.locator('#stitch-results img')).to_have_count(4)
        page.wait_for_function("[...document.querySelectorAll('#stitch-results img')].every(i=>i.naturalWidth>0)")
        page.locator('#stitch-results').screenshot(path=out(2)/'image_stitching.png')
        expect(page.locator('#image-returns .card')).to_have_count(9)
        page.locator('#image-returns').screenshot(path=out(2)/'image_function_returns.png')
        page.locator('#record').click()
        expect(page.locator('#status')).to_contain_text('錄音中',timeout=15_000)
        page.wait_for_timeout((seconds+.5)*1000)
        page.locator('#record').click()
        expect(page.locator('#messages article')).to_have_count(1,timeout=155_000)
        expect(page.locator('#messages article').first).to_contain_text('2048')
        page.locator('#audio').set_input_files(scratch.root/'followup.wav')
        page.locator('#send').click()
        expect(page.locator('#messages article')).to_have_count(2,timeout=155_000)
        expect(page.locator('#status')).to_contain_text('第 2 輪')
        expect(page.locator('#messages article').last).to_contain_text('2048')
        loaded=page.locator('#messages audio').last
        loaded.evaluate('(audio) => { audio.muted=true; return audio.play(); }')
        page.wait_for_function("[...document.querySelectorAll('#messages audio')].at(-1).currentTime > 0.15")
        loaded.evaluate('(audio) => audio.pause()')
        page.locator('#voice-panel').screenshot(path=out(2)/'voice_browser.png')
        checks['homework2']={'used_simulated_microphone':True,'uploaded_followup':True,
            'browser_audio_played':True,'messages':page.locator('#messages').inner_text()}

        page.goto(base+'/homework/3')
        expect(page.locator('#skill-results img')).to_have_count(3)
        page.wait_for_function("[...document.querySelectorAll('#skill-results img')].every(i=>i.naturalWidth>0)")
        page.locator('#skill-results').screenshot(path=out(3)/'skill_results.png')
        expect(page.locator('#custom-trace')).to_contain_text('run_image_code')
        page.locator('#custom-trace').screenshot(path=out(3)/'react_trace.png')
        checks['homework3']={'three_output_images':True,'generated_program_visible':True}
        assert not errors, errors
        browser.close()
    write(ROOT/'browser_checks.json',checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=5012)
    verify(parser.parse_args().port)
