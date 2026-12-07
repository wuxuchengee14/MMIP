"""Check timeline annotations by sampling original video pixels and audio activity."""
import re
import subprocess

import imageio_ffmpeg
import numpy as np

from prepare import ANNOTATIONS, DATA, OUTPUT, digest, read, write


def measure():
    metadata = read(ANNOTATIONS)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    measured = {}
    for video, expected_hash in metadata['sources_sha256'].items():
        path = DATA/'media'/f'{video}.mp4'
        if digest(path) != expected_hash:
            raise ValueError(f'Changed source video: {video}')
        raw = subprocess.check_output([ffmpeg,'-v','error','-i',str(path),'-vf','fps=10,scale=480:270',
                                      '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
        frames = np.frombuffer(raw,dtype=np.uint8).reshape(-1,270,480,3)
        panel = frames[:,111:210,175:448].astype(np.int16)
        probe = subprocess.run([ffmpeg,'-i',str(path),'-t','0','-f','null','-'],
                               capture_output=True,check=True).stderr.decode(errors='replace')
        audio = ''
        if re.search(r'Stream #0:[^\r\n]+Audio:',probe.split('Stream mapping:',1)[0]):
            audio = subprocess.run([ffmpeg,'-i',str(path),'-vn','-af','silencedetect=noise=-34dB:d=0.20',
                                    '-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace')
        activity, start = [], 0.
        for tag,t in re.findall(r'silence_(start|end):\s*(\d+(?:\.\d+)?)',audio):
            timestamp = float(t)
            if tag == 'start' and timestamp > start:
                activity.append((start,timestamp))
            elif tag == 'end':
                start = timestamp
        for i in range(3):
            frame_time = 3 + i*7
            matches = np.flatnonzero(np.abs(panel-panel[frame_time*10]).mean(axis=(1,2,3)) < 1.6)
            if matches.size == 0 or np.any(np.diff(matches) != 1):
                raise ValueError(f'Unstable or repeated panel state at {video}/{i+1}')
            visible = [float(matches[0])/10, float(matches[-1]+1)/10]
            spoken = [(start,end) for start,end in activity if i*7 <= start < (i+1)*7]
            voice = [round(spoken[0][0],3),round(spoken[-1][1],3)] if spoken else None
            tag = f'{video}-{i+1:02d}'
            for gold in metadata['events'][tag]['windows']:
                observed = visible if gold['modality']=='visual' else voice
                target = [gold['start'],gold['end']]
                if observed is None or any(abs(a-b)>.02 for a,b in zip(observed,target)):
                    raise ValueError(f'{tag} {gold["modality"]}: {observed} differs from {target}')
            measured[tag] = {'video_sha256':expected_hash,'panel_probe_s':frame_time,
                             'visible_state_s':visible,'utterance_activity_s':voice}
    write(OUTPUT/'video_boundaries.json',{'video_fps':10,'audio_threshold_db':-34,'audio_pause_s':.20,'events':measured})
    print(f'Checked {len(measured)} scene boundaries against the MP4s.',flush=True)


if __name__=='__main__':
    measure()
