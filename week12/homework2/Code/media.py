"""Image, acquisition and Windows speech tools returning structured observations."""
from functools import cached_property
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageEnhance,ImageFont,ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import Tool,device,sha,weights

DATA=Path(__file__).resolve().parents[1]/'Data'
PHOTO='https://upload.wikimedia.org/wikipedia/commons/a/aa/NASA_Earth_America_2002.jpg'
PHOTO_PAGE='https://commons.wikimedia.org/wiki/File:NASA_Earth_America_2002.jpg'
PHOTO_SHA='8f894b34149eca7be94d34edf0bd8ac19447ea7a4b9f124efd0130218f8b214e'
NASA_PHOTO='https://assets.science.nasa.gov/dynamicimage/assets/science/esd/climate/2023/12/ImageWall5_1920x1200-80.jpg?fit=clip&h=1200&w=1920'
NASA_SHA='8b91ac0233ff11b2ad2693a82d7824fec21dcce89e75cca79381f0bb77186347'
ASSET=DATA/'blue-marble.jpg'


class Workspace:
    def __init__(self,root,online=False):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.online=online

    def file(self,name,suffixes):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}',name) or Path(name).suffix.lower() not in suffixes:
            raise ValueError('Use a workspace filename with an allowed extension')
        path=self.root/name
        if path.resolve().parent!=self.root or path.is_symlink():
            raise ValueError('The file must stay in the current workspace')
        return path

    def image(self,name):
        path=self.file(name,{'.jpg','.jpeg','.png'})
        with Image.open(path) as raw:
            if raw.width*raw.height>16_000_000:
                raise ValueError('Image exceeds the pixel budget')
            return ImageOps.exif_transpose(raw).convert('RGB')

    def save(self,image,name):
        path=self.file(name,{'.png'})
        image.save(path)
        return {'file':name,'width':image.width,'height':image.height,'sha256':sha(path)}

    def acquire_photo(self,source:str='blue-marble'):
        from hashlib import sha256
        if source!='blue-marble':
            raise ValueError('Supported public photo ID: blue-marble')
        url,expected=(NASA_PHOTO,NASA_SHA) if self.online else (PHOTO,PHOTO_SHA)
        if self.online:
            import requests,truststore
            truststore.inject_into_ssl()
            try:
                with requests.get(url,timeout=25,stream=True,allow_redirects=False) as response:
                    response.raise_for_status()
                    if response.status_code!=200:
                        raise ValueError('Photo source did not return a direct image response')
                    data=bytearray()
                    for chunk in response.iter_content(64*1024):
                        data.extend(chunk)
                        if len(data)>2_000_000:
                            raise ValueError('Photo exceeds the download budget')
            except requests.RequestException as error:
                raise RuntimeError(f'Photo download failed: {error}') from error
        else:
            data=ASSET.read_bytes()
        if sha256(data).hexdigest()!=expected:
            raise ValueError('Source does not match the pinned NASA photo bytes')
        with Image.open(BytesIO(data)) as raw:
            picture=ImageOps.exif_transpose(raw).convert('RGB')
        return {**self.save(picture,'source.png'),'source':url,'credit':'NASA Goddard Space Flight Center',
                'provenance':'network' if self.online else 'verified_snapshot','original_sha256':expected}

    def inspect_image(self,image:str):
        picture=self.image(image)
        return {'file':image,'width':picture.width,'height':picture.height,'mode':picture.mode,
                'mean_luma':round(float(np.asarray(picture.convert('L')).mean()),2),
                'sha256':sha(self.file(image,{'.png','.jpg','.jpeg'}))}

    def split_overlap(self,image:str):
        picture=self.image(image)
        left_end=round(picture.width*.65)
        right_start=round(picture.width*.35)
        return {'left':self.save(picture.crop((0,0,left_end,picture.height)),'left.png'),
                'right':self.save(picture.crop((right_start,0,picture.width,picture.height)),'right.png'),
                'overlap_px':left_end-right_start}

    def stitch_images(self,left:str,right:str,output:str):
        first,second=(np.asarray(self.image(name)) for name in (left,right))
        sift=cv2.SIFT_create(nfeatures=3000)
        pa,da=sift.detectAndCompute(cv2.cvtColor(first,cv2.COLOR_RGB2GRAY),None)
        pb,db=sift.detectAndCompute(cv2.cvtColor(second,cv2.COLOR_RGB2GRAY),None)
        if da is None or db is None or len(db)<2:
            raise ValueError('Not enough distinct image features')
        match=cv2.BFMatcher().knnMatch(da,db,k=2)
        good=[m for pair in match if len(pair)==2 for m,n in [pair] if m.distance<.73*n.distance]
        if len(good)<8:
            raise ValueError('Not enough reliable correspondences')
        offsets=np.array([np.array(pa[m.queryIdx].pt)-pb[m.trainIdx].pt for m in good])
        middle=np.median(offsets,axis=0)
        inliers=np.linalg.norm(offsets-middle,axis=1)<3.
        if inliers.sum()<8 or inliers.mean()<.55:
            raise ValueError('Images do not have an adequate common translation')
        dx,dy=np.rint(np.median(offsets[inliers],axis=0)).astype(int)
        ha,wa=first.shape[:2]; hb,wb=second.shape[:2]
        x0,y0=min(0,dx),min(0,dy)
        x1,y1=max(wa,dx+wb),max(ha,dy+hb)
        if (x1-x0)*(y1-y0)>16_000_000:
            raise ValueError('Stitch canvas exceeds the pixel budget')
        tx,ty=max(0,dx),max(0,dy)
        ux,uy=min(wa,dx+wb),min(ha,dy+hb)
        if tx>=ux or ty>=uy:
            raise ValueError('No valid overlap')
        canvas=np.zeros((y1-y0,x1-x0,3),dtype=np.uint8)
        canvas[-y0:ha-y0,-x0:wa-x0]=first
        canvas[dy-y0:dy+hb-y0,dx-x0:dx+wb-x0]=second
        a=first[ty:uy,tx:ux].astype(np.uint16)
        b=second[ty-dy:uy-dy,tx-dx:ux-dx].astype(np.uint16)
        canvas[ty-y0:uy-y0,tx-x0:ux-x0]=((a+b+1)//2).astype(np.uint8)
        return {**self.save(Image.fromarray(canvas),output),'dx':int(dx),'dy':int(dy),'good_matches':len(good),
                'inliers':int(inliers.sum()),'overlap_width':int(ux-tx),'mean_overlap_abs_error':round(float(np.abs(a.astype(int)-b).mean()),4)}

    def crop_image(self,image:str,output:str,left:float,top:float,right:float,bottom:float):
        if not (0<=left<right<=1 and 0<=top<bottom<=1):
            raise ValueError('Use ordered normalized crop fractions from zero to one')
        p=self.image(image)
        box=(round(left*p.width),round(top*p.height),round(right*p.width),round(bottom*p.height))
        if box[0]==box[2] or box[1]==box[3]:
            raise ValueError('Crop is empty after rounding')
        return {**self.save(p.crop(box),output),'box_px':box}

    def resize_image(self,image:str,output:str,width:int):
        if not 16<=width<=2048:
            raise ValueError('Width must be 16–2048 pixels')
        p=self.image(image)
        new_height=max(1,round(width*p.height/p.width))
        if width*new_height>16_000_000:
            raise ValueError('Resize exceeds the pixel budget')
        return self.save(p.resize((width,new_height),Image.Resampling.LANCZOS),output)

    def adjust_contrast(self,image:str,output:str,factor:float):
        if not .5<=factor<=2.:
            raise ValueError('Contrast factor must be 0.5–2.0')
        return {**self.save(ImageEnhance.Contrast(self.image(image)).enhance(factor),output),'factor':factor}

    def annotate_image(self,image:str,output:str,label:str):
        if not 0<len(label)<=55:
            raise ValueError('Label length must be 1 through 55')
        p=self.image(image);d=ImageDraw.Draw(p)
        font=ImageFont.load_default(size=max(12,min(32,p.width//20)))
        height=font.size+18
        d.rectangle((0,p.height-height,p.width,p.height),fill='#172735')
        d.text((12,p.height-height+6),label,fill='#f3f5f5',font=font)
        return {**self.save(p,output),'label':label}

    @cached_property
    def vision(self):
        from transformers import AutoModelForImageTextToText,AutoProcessor
        location=weights('vlm');where,dtype=device()
        model=AutoModelForImageTextToText.from_pretrained(location,dtype=dtype,use_safetensors=True,
                  trust_remote_code=False).eval().to(where)
        return model,AutoProcessor.from_pretrained(location,trust_remote_code=False),where

    def describe_scene(self,image:str):
        import torch
        from transformers import GenerationConfig
        picture=self.image(image)
        picture.thumbnail((448,448))
        model,processor,where=self.vision
        blocks=[{'type':'image','image':picture},{'type':'text','text':'用一個繁體中文短句只描述畫面中可見的主體。'}]
        inp=processor.apply_chat_template([{'role':'user','content':blocks}],tokenize=True,return_dict=True,
                return_tensors='pt',add_generation_prompt=True).to(where)
        config=GenerationConfig(do_sample=False,max_new_tokens=45,eos_token_id=model.generation_config.eos_token_id,
                                pad_token_id=model.generation_config.pad_token_id)
        with torch.inference_mode():
            out=model.generate(**inp,generation_config=config,use_model_defaults=False)
        return {'file':image,'caption':processor.decode(out[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip(),
                'model':'Qwen3-VL-2B-Instruct'}

    @cached_property
    def speech(self):
        from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
        location=weights('whisper');where,dtype=device()
        model=AutoModelForSpeechSeq2Seq.from_pretrained(location,dtype=dtype,use_safetensors=True).eval().to(where)
        return model,AutoProcessor.from_pretrained(location),where

    def speech_to_text(self,audio:str):
        import torch,imageio_ffmpeg
        path=self.file(audio,{'.wav','.webm','.ogg','.m4a'})
        if path.stat().st_size>8_000_000:
            raise ValueError('Audio exceeds the upload budget')
        result=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-i',str(path),
                '-t','30','-map','0:a:0','-ar','16000','-ac','1','-f','f32le','pipe:1'],capture_output=True,timeout=35)
        if result.returncode or not result.stdout:
            raise ValueError('No readable speech audio')
        waveform=np.frombuffer(result.stdout,dtype='<f4')
        model,processor,where=self.speech
        batch=processor(waveform,sampling_rate=16000,return_attention_mask=True,return_tensors='pt')
        with torch.inference_mode():
            output=model.generate(input_features=batch.input_features.to(where,model.dtype),
                attention_mask=batch.attention_mask.to(where),language='zh',task='transcribe',max_new_tokens=96,do_sample=False)
        return {'file':audio,'text':processor.batch_decode(output,skip_special_tokens=True)[0].strip(),
                'seconds':round(len(waveform)/16000,2),'model':'Whisper base'}

    def text_to_speech(self,text:str,output:str):
        if not 1<=len(text)<=400:
            raise ValueError('Speech text must contain 1–400 characters')
        path=self.file(output,{'.wav'})
        with TemporaryDirectory(prefix='week12-tts-') as scratch:
            temp=Path(scratch)/'script.txt';temp.write_text(text,encoding='utf-8')
            result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
                str(Path(__file__).with_name('speak.ps1')),str(temp),str(path)],capture_output=True,timeout=50)
        if result.returncode or not path.is_file():
            raise RuntimeError('Windows zh-TW speech generation failed')
        import wave
        with wave.open(str(path),'rb') as f:
            seconds=f.getnframes()/f.getframerate()
        return {'file':output,'seconds':round(seconds,2),'voice':'Windows zh-TW','sha256':sha(path)}

    def tools(self):
        return [Tool(name,description,getattr(self,name)) for name,description in [
          ('inspect_image','Report dimensions, brightness and file hash. Takes an existing workspace image.'),
          ('split_overlap','Create left.png and right.png overlapping crops from an existing image.'),
          ('stitch_images','Stitch two overlapping images, using SIFT and translation alignment.'),
          ('crop_image','Crop with left/top/right/bottom normalized fractions.'),
          ('resize_image','Resize an existing image to a target width, keeping aspect ratio.'),
          ('adjust_contrast','Apply a contrast factor between 0.5 and 2.0.'),
          ('annotate_image','Add one short visible label at the bottom of an existing image.'),
          ('describe_scene','Use Qwen3-VL to describe what is actually visible in a workspace image.'),
          ('acquire_photo','Acquire the verified NASA Earth photo blue-marble and create source.png.'),
          ('text_to_speech','Synthesize a Traditional Chinese WAV in the workspace.'),
          ('speech_to_text','Transcribe an existing workspace audio file in Chinese with Whisper.')]]
