"""Compare two local LLMs and three prompt styles on two paraphrased tasks."""
import argparse
from pathlib import Path
import re
from time import perf_counter

from business import tools
from common import Agent,LLM,MODELS,STYLES,read,write

OUTPUT=Path(__file__).resolve().parents[1]/'Output'
CASES=[
 ('cart-a','請用工具查 D4 是哪件商品、現貨有幾件，再試算兩件的含運總價。列出商品名、庫存、運費、總價。'),
 ('cart-b','我打算一次買兩個編號 D4。先查商品資料和倉庫，再跑購物車試算。回我品名、現貨數量、運費及最後要付多少。'),
 ('return-a','幫我用工具追蹤訂單 R104，告訴我有沒有送達、送達日期、今天是否還能退貨及退貨截止日。'),
 ('return-b','R104 這筆我可能要退。查物流進度和退貨資格，回答簽收日期、現在是否仍可申請、最後哪一天可退。'),
]


def score(name,task):
    calls={step['action'] for step in task['trace'] if 'error' not in step['observation']}
    answer=task['answer'].replace(',','').replace('，','')
    if name.startswith('cart'):
        required={'lookup_product','check_stock','quote_cart'}
        facts=('Dock' in answer or '擴充座' in answer) and bool(re.search(r'(?<!\d)7(?!\d)|七件',answer)) and '2580' in answer and bool(re.search(r'免運|免費|(?:運費|shipping)\D{0,8}0(?!\d)',answer,re.I))
    else:
        required={'track_order','check_return'}
        explicit_days=re.findall(r'(?:截止(?:日期|日)?|最晚|最後|最后)[為为是於于：:\s]*(?:2026[-/年])?12[-/月](\d{1,2})(?!\d)',answer)
        facts=(bool(re.search('2026[-/年]0?12[-/月]0?2|12月0?2',answer)) and bool(re.search('2026[-/年]0?12[-/月]0?9|12月0?9',answer))
               and bool(re.search('送達|送达|簽收|签收|已收貨|已交付',answer))
               and bool(re.search('可退|可以|能申請|能退|符合|可申請|可申请|能申请',answer))
               and not bool(re.search('不可退|不能退|無法退|无法退|已經過期|已经过期',answer))
               and all(int(day)==9 for day in explicit_days))
    return {'required_tools':sorted(required),'called_tools':sorted(calls),'tool_ok':required<=calls,'answer_ok':bool(facts),
            'passed':task['final'] and required<=calls and bool(facts)}


def main():
    data={}
    for key in ('qwen','phi'):
        model=LLM(key)
        for style in STYLES:
            agent=Agent(model,tools(),'Store data is synthetic. Respect all requested tool lookups. IDs D4 and R104 are exact.',style,max_steps=7)
            start=perf_counter()
            result=[]
            for (name,_),task in zip(CASES,agent.many([q for _,q in CASES])):
                result.append({'id':name,**task,**score(name,task)})
            data[f'{key}-{style}']={'model':MODELS[key][:2],'style':style,'seconds':perf_counter()-start,'results':result}
            write(OUTPUT/'experiment.json',data)
            print(key,style,sum(row['passed'] for row in result),'/ 4',flush=True)
        del agent,model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rescore',action='store_true',help='Recheck already measured answers against the same tool outputs')
    if parser.parse_args().rescore:
        path=OUTPUT/'experiment.json'
        stored=read(path)
        for method in stored.values():
            for row in method['results']:
                row.update(score(row['id'],row))
        write(path,stored)
    else:
        main()
