"""Use the open-source smolagents tool loop with both skills and bounded generated code."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys
from uuid import uuid4

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'homework2'/'Code'))
from media import Workspace
from common import LLM,Tool,dump,parse_json,sha,write
from pixels import interpret

from smolagents import Tool as FrameworkTool,ToolCallingAgent
from smolagents.models import ChatMessage,ChatMessageToolCall,ChatMessageToolCallFunction,MessageRole,Model

HOME=Path(__file__).resolve().parents[1]
OUTPUT=HOME/'Output'
SKILLS=HOME/'Skills'


def skill(name):
    document=(SKILLS/name/'SKILL.md').read_text(encoding='utf-8')
    _,front,body=document.split('---',2)
    metadata=yaml.safe_load(front)
    if metadata.get('name')!=name:
        raise ValueError('Skill metadata mismatch')
    return {'name':name,'description':metadata['description'],'instructions':body.strip(),
            'sha256':sha(SKILLS/name/'SKILL.md')}


def toolset(workspace):
    def skill_seam():
        return skill('review-panorama-seam')

    def skill_preview():
        return skill('prepare-image-preview')

    def run_image_code(image:str,output:str,code:str):
        try:
            result=interpret(code,workspace.image(image))
        except (TypeError,SyntaxError) as error:
            raise ValueError(str(error)) from error
        dest=workspace.save(result,output)
        generated=workspace.file('generated_filter.py',{'.py'})
        generated.write_text(code.rstrip()+'\n',encoding='utf-8')
        return {**dest,'program':generated.name,'program_sha256':sha(generated)}

    return workspace.tools()+[Tool('skill_seam','Read the review-panorama-seam Agent Skill instructions.',skill_seam),
        Tool('skill_preview','Read the prepare-image-preview Agent Skill instructions.',skill_preview),
        Tool('run_image_code','Interpret new Python statements for unsupported image tasks. Args image, output, code. '
             'Input img. Allowed assignments, variable names, integer literals, RGB tuples, +, -, >, <, >=, <=, ==. '
             'Primitives: channel(img,i) with 0=R, 1=G, 2=B. Use maximum(a,b), not built-in max. minimum(a,b) also works. '
             'paint(img, mask, (r,g,b)) returns a NEW image; assign it to result. Example generic code: '
             'red = channel(img, 0)\nmask = red > 120\nresult = paint(img, mask, (10,20,30)). '
             'All lines must assign a variable. Recover from a rejected statement by adjusting syntax.',run_image_code)]


class BoundTool(FrameworkTool):
    skip_forward_signature_validation=True
    output_type='string'

    def __init__(self,tool,trace):
        super().__init__()
        self.tool,self.trace=tool,trace
        self.name,self.description=tool.name,tool.description
        mapping={'str':'string','int':'integer','float':'number','bool':'boolean'}
        self.inputs={key:{'type':mapping[value['type']],'description':key+(' (optional)' if not value['required'] else ''),
                          **({'nullable':True} if not value['required'] else {})}
                     for key,value in tool.definition()['args'].items()}

    def forward(self,**kwargs):
        try:
            result=self.tool.invoke(kwargs)
        except (TypeError,ValueError,KeyError,OSError,RuntimeError) as error:
            result={'error':str(error)}
        self.trace[-1]['observation']=result
        return dump(result)


class LocalModel(Model):
    def __init__(self,llm,trace,definitions):
        super().__init__()
        self.llm,self.trace,self.definitions=llm,trace,definitions
        self.model_id=llm.key

    def generate(self,messages,stop_sequences=None,tools_to_call_from=None,**kwargs):
        instruction=('Select one action using skill, function or generated code after considering the available menu. '
          'Load the relevant skill on a task asking for it. For unfamiliar image processing use generated code only after '
          'checking whether an installed skill or ordinary tool can do it. Explicitly meet requested file names and validation. '
          'JSON only: {"action":"name","args":{},"note":"brief decision summary"}. '
          'When finished use {"action":"final_answer","args":{"answer":"Traditional Chinese reply"}}. '
          'Program code strings must contain escaped newlines. Use true existing filenames. Menu: '+dump(self.definitions))
        history=[]
        for message in messages:
            role=message.role.value if hasattr(message.role,'value') else message.role
            if role=='system':
                continue
            content=message.content
            if isinstance(content,list):
                content='\n'.join(str(x.get('text','')) for x in content if isinstance(x,dict))
            if content:
                history.append({'role':role,'content':content})
        if tools_to_call_from is None:
            return ChatMessage(role=MessageRole.ASSISTANT,content='未在步數上限內完成任務。')
        raw=self.llm.complete([[{'role':'system','content':instruction},{'role':'user','content':dump(history)}]])[0]
        try:
            choice=parse_json(raw); name=choice['action']; args=choice.get('args',{})
            if name not in self.definitions or not isinstance(args,dict):
                raise ValueError('Action or arguments unavailable')
        except ValueError:
            name,args='invalid_action',{}
            choice={}
        self.trace.append({'step':len(self.trace)+1,'choices':self.definitions,'action':name,'args':args,
                           'summary':str(choice.get('note',''))[:140],
                           'observation':{'answer':args.get('answer')} if name=='final_answer' else None})
        return ChatMessage(role=MessageRole.ASSISTANT,content=dump({'action':name,'args':args}),tool_calls=[
            ChatMessageToolCall(id=uuid4().hex,type='function',function=ChatMessageToolCallFunction(name=name,arguments=args))])


TASKS={
 'seam':('請先讀取 review-panorama-seam Skill，再把 left.png 和 right.png 拼成 reviewed.png，'
         '用工具檢查成品尺寸，回報檔案和拼接證據。'),
 'preview':('請先讀取 prepare-image-preview Skill。把 source.png 的對比調為 1.10 存 contrast.png，'
            '縮為 480 像素寬存 preview.png，檢查最後尺寸，回報檔案。'),
 'custom':('請先閱讀 review-panorama-seam 和 prepare-image-preview 兩個 Skills，判斷它們是否有選擇性像素 recoloring 程式。'
           '對 source.png 寫新 Python 像素程式，只有藍色通道 B 大於紅綠通道的最大值加 28（B > max(R,G) + 28）的像素改成 RGB(255,0,160)，'
           '其他像素原樣保留。將新程式實際執行、成品放 filter.png，成功後另行呼叫 inspect_image 查看 filter.png 尺寸，再回覆。'),
}


def run_case(llm,name):
    workspace=Workspace(OUTPUT/name)
    workspace.acquire_photo()
    if name=='seam':
        workspace.split_overlap('source.png')
    raw=toolset(workspace)
    assert len(raw)==14
    trace=[]
    definitions={tool.name:tool.definition() for tool in raw}
    definitions['final_answer']={'purpose':'Return verified final answer','args':{'answer':{'type':'str','required':True}}}
    agent=ToolCallingAgent(tools=[BoundTool(t,trace) for t in raw],model=LocalModel(llm,trace,definitions),
                           max_steps=12,verbosity_level=0,max_tool_threads=1)
    answer=agent.run(TASKS[name])
    result={'framework':'smolagents.ToolCallingAgent','framework_version':'1.22.0','question':TASKS[name],
            'answer':str(answer),'trace':trace,'skill_choices':2,'function_choices':11,'generated_code_choices':1}
    successes={entry['action'] for entry in trace if isinstance(entry['observation'],dict) and 'error' not in entry['observation']}
    if name=='seam':
        file='reviewed.png'; required={'skill_seam','stitch_images','inspect_image'}
        equal=(workspace.root/file).is_file() and np.array_equal(workspace.image(file),workspace.image('source.png'))
        result['check']={'exact_pixels':bool(equal),'passed':bool(equal) and required<=successes and 'final_answer' in successes}
    elif name=='preview':
        file='preview.png';required={'skill_preview','adjust_contrast','resize_image','inspect_image'}
        valid=(workspace.root/file).is_file() and workspace.image(file).size==(480,480)
        result['check']={'correct_size':bool(valid),'passed':bool(valid) and required<=successes and 'final_answer' in successes}
    else:
        file='filter.png'; required={'skill_preview','skill_seam','run_image_code','inspect_image'}
        image=np.asarray(workspace.image('source.png')); linear=image.astype(np.int16)
        mask=linear[:,:,2]>np.maximum(linear[:,:,0],linear[:,:,1])+28
        expected=image.copy();expected[mask]=(255,0,160)
        valid=(workspace.root/file).is_file() and np.array_equal(workspace.image(file),expected)
        sequence=[r['action'] for r in trace]
        code_after_skills='run_image_code' in sequence and all(a in sequence and sequence.index(a)<sequence.index('run_image_code') for a in ('skill_seam','skill_preview'))
        result['check']={'exact_pixels':bool(valid),'affected_pixels':int(mask.sum()),'code_after_skills':code_after_skills,
            'passed':bool(valid) and required<=successes and code_after_skills and 'final_answer' in successes}
    write(OUTPUT/f'{name}.json',result)
    print(name,result['check'],sorted(successes),flush=True)
    if not result['check']['passed']:
        raise RuntimeError(f'{name} did not satisfy its acceptance checks; see {name}.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=(*TASKS,'all'),default='all')
    option=parser.parse_args(); model=LLM()
    for name in TASKS if option.case=='all' else (option.case,):
        run_case(model,name)
