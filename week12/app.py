"""Local evidence viewer and voice conversation for the Week 12 agent lab."""
from pathlib import Path
from shutil import copyfile
from threading import Lock
from uuid import uuid4
import sys

from flask import Flask,abort,jsonify,render_template,request,send_from_directory

from common import LLM,ROOT,RUNTIME,read
sys.path.insert(0,str(ROOT/'homework2'/'Code'))
from media import Workspace
from homework2.Code.run import invoke

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=8_000_000
lock=Lock()
agent_model=None
sessions={}


def report_file(number,name):
    return read(ROOT/f'homework{number}'/'Output'/name)


def tool_cards(record):
    cards={}
    for turn in record:
        for step in turn['trace']:
            if step['action']!='final' and 'error' not in step['observation']:
                cards.setdefault(step['action'],step['observation'])
    return cards


@app.get('/')
@app.get('/homework/<int:number>')
def evidence(number=1):
    if number==1:
        matrix=report_file(1,'experiment.json')
        cases=matrix['qwen-checklist']['results']
        data={'matrix':matrix,'cards':tool_cards(cases),'cases':cases}
    elif number==2:
        online=report_file(2,'online.json');post=report_file(2,'postprocessing.json')
        voice=report_file(2,'voice.json')
        data={'cards':tool_cards([online,post]),'online':online,'post':post,'cache':report_file(2,'cache.json'),'voice':voice}
    elif number==3:
        data={name:report_file(3,name+'.json') for name in ('seam','preview','custom')}
    else:
        abort(404)
    return render_template('lab.html',number=number,data=data)


@app.get('/evidence/<int:number>/<path:name>')
def media(number,name):
    if number not in (1,2,3) or Path(name).suffix not in {'.png','.wav','.json'}:
        abort(404)
    return send_from_directory(ROOT/f'homework{number}'/'Output',name,conditional=True)


@app.post('/voice')
def converse():
    global agent_model
    uploaded=request.files.get('audio')
    if not uploaded or Path(uploaded.filename).suffix.lower() not in {'.wav','.webm','.ogg','.m4a'}:
        return jsonify(error='請選擇 WAV、WebM、OGG 或 M4A。'),400
    with lock:
        token=request.form.get('session','')
        if token not in sessions:
            token=uuid4().hex
            workspace=Workspace(RUNTIME/'voice_ui'/token)
            source=ROOT/'homework2'/'Output'/'cache_disabled'/'panorama.png'
            copyfile(source,workspace.root/'panorama.png')
            if len(sessions)>=3:
                sessions.pop(next(iter(sessions)))
            sessions[token]=(workspace,[])
        workspace,turns=sessions[token]
        suffix=Path(uploaded.filename).suffix.lower()
        incoming='request_'+uuid4().hex[:10]+suffix
        uploaded.save(workspace.file(incoming,{'.wav','.webm','.ogg','.m4a'}))
        try:
            if agent_model is None:
                agent_model=LLM()
            speech=workspace.speech_to_text(incoming)
            if not speech['text']:
                return jsonify(error='沒有辨識到語音。'),400
            question=speech['text']
            if turns:
                question='前文資料（供辨識追問）\n'+'\n'.join(q+' → '+a for q,a in turns[-3:])+'\n目前問題：'+question
            result=invoke(agent_model,workspace,question,max_steps=7)
            outgoing=workspace.text_to_speech(result['answer'][:400],'reply_'+uuid4().hex[:10]+'.wav')
        except (OSError,ValueError,RuntimeError) as error:
            return jsonify(error=str(error)),400
        turns.append((speech['text'],result['answer']))
        del turns[:-5]
        return jsonify(session=token,heard=speech['text'],answer=result['answer'],actions=[s['action'] for s in result['trace']],
            audio=f'/voice-media/{token}/{outgoing["file"]}',turn=len(turns))


@app.get('/voice-media/<token>/<name>')
def voice_file(token,name):
    if token not in sessions or not name.startswith('reply_') or not name.endswith('.wav'):
        abort(404)
    return send_from_directory(sessions[token][0].root,name,conditional=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=5012)
    app.run(host='127.0.0.1',port=parser.parse_args().port,threaded=True,use_reloader=False)
