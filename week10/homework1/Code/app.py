"""Serve the selected RAG pipeline and its local browser interface."""
import argparse
from dataclasses import asdict
from threading import Lock
import time

from flask import Flask, jsonify, render_template, request

from dataset import read
from rag import Context, Embedder, Generator, Index, OUT, catalog

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32_000


class Chat:
    def __init__(self):
        self.config = read(OUT/'selected.json')
        documents = catalog()
        self.context = Context(documents)
        self.embedding = Embedder()
        self.index = Index(self.embedding,documents,self.config['size'],self.config['overlap'])
        self.generator = Generator()
        self.lock = Lock()

    def respond(self, question, history):
        start = time.perf_counter()
        with self.lock:
            query, scope = self.context.resolve(question,history)
            encoded = self.embedding.encode([query],query=True)[0]
            hits,_ = self.index.search(encoded,scope,self.config['k'])
            answer = self.generator.answer(question,query,hits,self.config['prompt'])
        return {'answer':answer['answer'], 'insufficient':answer['insufficient'],
                'references':[{'number':number, **asdict(hits[number-1][0])} for number in answer['refs']],
                'query':query, 'active':scope, 'elapsed_ms':round((time.perf_counter()-start)*1000)}


@app.get('/')
def home():
    conf = app.config['CHAT'].config
    return render_template('chat.html', vectors=conf['vectors'], model='Qwen3-1.7B')


@app.post('/api/chat')
def chat():
    payload = request.get_json(silent=True)
    question = payload.get('question') if isinstance(payload,dict) else None
    history = payload.get('history',[]) if isinstance(payload,dict) else []
    if not isinstance(question,str) or not 1 <= len(question.strip()) <= 500:
        return jsonify(error='請輸入 1 至 500 個字。'),400
    if not isinstance(history,list) or len(history)>12 or any(not isinstance(h,str) or len(h)>500 for h in history):
        return jsonify(error='對話記錄格式不正確。'),400
    return jsonify(app.config['CHAT'].respond(question.strip(),history))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error='訊息內容太長。'),413


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=5010)
    args = parser.parse_args()
    app.config['CHAT'] = Chat()
    app.run(host='127.0.0.1',port=args.port)
