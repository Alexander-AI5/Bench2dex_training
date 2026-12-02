"""Align official trial 1 video and its source demo by simulated seconds."""
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OBJECTS = [
    ('01-chef-can','主厨罐头','obj_002_master_chef_can_2','left'),
    ('02-msg','味精瓶','obj_171_msg_3','left'),
    ('03-milk','牛奶盒','obj_151_milk_box_4','right'),
    ('04-meat-can','午餐肉罐头','obj_010_potted_meat_can_5','right'),
]
BACKGROUND='#122527'
MUTED='#b1c6c3'
LIGHT='#ffffff'
GREEN='#83e0bf'
SIZE=(800,736)
PANEL=(400,300)
FPS=5


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def fonts(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',size)


def num(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def jpeg_frame(dataset, index):
    with Image.open(io.BytesIO(bytes(dataset[index]))) as frame:
        return frame.convert('RGB').resize(PANEL,Image.Resampling.LANCZOS)


def events(episode,times):
    prehoming=int(np.searchsorted(episode['time/sim_step'][:],episode['meta/homing_start_sim_step'][()]))
    result=[]
    for slug,name,key,side in OBJECTS:
        xyz=episode['objects/'+key+'/pose_world'][:prehoming,:3]
        high=xyz[:,2]>=xyz[0,2]+.02
        lift=np.flatnonzero(np.convolve(high.astype(int),np.ones(3,int),'valid')==3)[0]
        near=np.linalg.norm(xyz-xyz[-1],axis=1)<.015
        origins=np.flatnonzero(np.convolve(near.astype(int),np.ones(10,int),'valid')==10)
        settled=origins[origins>lift][0]
        result.append({'file':slug+'.mp4','name':name,'hand':side,'sim_lift_s':float(times[lift]),
                       'near_final_pose_s':float(times[settled]),'object_key':key})
    # Include the reach for the next item after the previous item has settled.
    # End the final clip at the first video sample at or after the start of homing.
    boundaries=[0]+[math.ceil((r['near_final_pose_s']+.5)*FPS) for r in result[:-1]]+[math.ceil(times[prehoming]*FPS)]
    for item,a,b in zip(result,boundaries,boundaries[1:]):
        item.update(start_frame=a,end_frame_exclusive=b,start_s=a/FPS,end_exclusive_s=b/FPS)
    return result


def render_frame(item,video,episode,times,i):
    t=i/FPS
    frame=int(np.argmin(np.abs(times-t)))
    assert abs(times[frame]-t)<1e-5
    img=Image.new('RGB',SIZE,BACKGROUND)
    draw=ImageDraw.Draw(img)
    hand='左手' if item['hand']=='left' else '右手'
    draw.text((12,5),hand+'　'+item['name'],font=fonts(25),fill=LIGHT)
    draw.text((530,6),'仿真时间',font=fonts(20),fill=MUTED)
    draw.text((624,9),f"{t:05.2f} s",font=num(21),fill=LIGHT)
    draw.text((13,43),'正式评测',font=fonts(21),fill=LIGHT)
    draw.text((108,44),'GR00T N1.7',font=num(18),fill=LIGHT)
    draw.text((414,43),'官方示范',font=fonts(21),fill=GREEN)
    draw.text((514,45),'episode 000001',font=num(17),fill=GREEN)
    draw.text((12,77),'双目左相机',font=fonts(15),fill=MUTED)
    draw.text((412,77),'双目左相机',font=fonts(15),fill=MUTED)
    pil=Image.fromarray(video[i])
    boxes=((0,0,320,240),(0,240,320,480) if item['hand']=='left' else (320,240,640,480))
    cams=('cam_stereo_left','cam_wrist_'+item['hand'])
    for j,(box,cam,y) in enumerate(zip(boxes,cams,(98,430))):
        img.paste(pil.crop(box).resize(PANEL,Image.Resampling.LANCZOS),(0,y))
        img.paste(jpeg_frame(episode['cameras/'+cam+'/rgb'],frame),(400,y))
    draw.line([(399,98),(399,729)], fill=BACKGROUND, width=2)
    draw.text((12,404),hand+'腕相机',font=fonts(15),fill=MUTED)
    draw.text((412,404),hand+'腕相机',font=fonts(15),fill=MUTED)
    draw.text((530,404),'首次抬起',font=fonts(15),fill=GREEN)
    draw.text((606,405),f"{item['sim_lift_s']:.2f} s",font=num(14),fill=GREEN)
    return img


def main():
    record=json.loads((ROOT/'ckpt/evaluation/attempt-01.json').read_text())
    policy=ROOT/'ckpt/evaluation'/record['replay']['file']
    demo=ROOT/record['anchor']
    assert sha(policy)==record['replay']['sha256'] and sha(demo)==record['anchor_sha256']
    raw=subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-i',str(policy),'-f','rawvideo','-pix_fmt','rgb24','-'])
    video=np.frombuffer(raw,np.uint8).reshape(-1,480,640,3)
    assert len(video)==record['replay']['camera_frames']==218
    with h5py.File(demo) as episode:
        ticks=episode['time/sim_step'][:]
        times=(ticks-ticks[0])/60
        items=events(episode,times)
        for item in items:
            path=OUT/item['file']
            with subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                                   '-s',f'{SIZE[0]}x{SIZE[1]}','-r',str(FPS),'-i','-','-an',
                                   '-vcodec','libx264','-threads','2','-preset','fast','-crf','21',
                                   '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE) as proc:
                for i in range(item['start_frame'],item['end_frame_exclusive']):
                    proc.stdin.write(render_frame(item,video,episode,times,i).tobytes())
                proc.stdin.close()
                if proc.wait()!=0:
                    raise RuntimeError('Failed to encode '+str(path))
            item['sha256']=sha(path)
            item['bytes']=path.stat().st_size
            print(item['file'],item['start_s'],item['end_exclusive_s'],item['sim_lift_s'],item['bytes'],flush=True)
    index={'episode':1,'seed':record['result']['episode_seed'],'checkpoint_sha256':record['checkpoint_sha256'],
           'policy_video':str(policy.relative_to(ROOT)),'policy_video_sha256':record['replay']['sha256'],
           'demo':record['anchor'],'demo_sha256':record['anchor_sha256'],'fps':FPS,
           'time_alignment':'Seconds relative to each episode start; source HDF5 sim_step at 60 Hz, scored replay samples every 12 physics steps.',
           'panels':'Columns: scored trial 1 and official recorded anchor. Rows: stereo-left and acting wrist.',
           'segmentation':'First sustained 2 cm rise for 3 source frames. Each nonfinal segment ends at the next 5 Hz sample after 0.5 s continuously within 1.5 cm of its pre-homing final XYZ. Final segment ends at homing.',
           'clips':items}
    (OUT/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    main()
