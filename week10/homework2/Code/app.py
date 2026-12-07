"""A loopback-only VideoRAG chat with playable source references."""
import argparse
from threading import Lock

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from corpus import DATA
from video_rag import VideoRAG


def create_app():
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 30_000
    engine = VideoRAG()
    lock = Lock()
    available_frames = {frame for segment in engine.segments for frame in segment['frames']}

    @app.get('/')
    def home():
        return render_template('chat.html', videos=engine.videos.values())

    @app.get('/media/<video>.mp4')
    def video_file(video):
        video = engine.videos.get(video)
        if video is None:
            abort(404)
        return send_from_directory(DATA, video['file'], conditional=True, mimetype='video/mp4')

    @app.get('/frame/<path:frame>')
    def frame_file(frame):
        if frame not in available_frames:
            abort(404)
        return send_from_directory(DATA, frame, conditional=True)

    @app.post('/api/chat')
    def chat():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='請送出有效的問題。'), 400
        question, history = data.get('question'), data.get('history', [])
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 450:
            return jsonify(error='請輸入 1 至 450 字的問題。'), 400
        if not isinstance(history, list) or len(history) > 16 or any(
                not isinstance(entry, str) or not 1 <= len(entry.strip()) <= 450 for entry in history):
            return jsonify(error='對話紀錄格式不符。'), 400
        with lock:
            result = engine.answer(question.strip(), [entry.strip() for entry in history])
        return jsonify(answer=result['answer'], references=result['references'], latency_s=result['latency_s'],
                       insufficient=result['insufficient'], scope=[engine.videos[x]['title'] for x in result['scope']])

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5011)
    args = parser.parse_args()
    create_app().run(host='127.0.0.1', port=args.port, threaded=True, use_reloader=False)
