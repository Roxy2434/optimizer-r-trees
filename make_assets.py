"""Generate still images, GIFs and playable MP4s from a fresh experiment run."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiment import experiment, summary


TEAL = '#16758B'
RUST = '#AB4B29'
SLATE = '#51636C'
NAVY = '#17313D'
PURPLE = '#7144AF'
PAPER = '#F8FAFA'
GRID = '#D9E1E2'
FPS = 30
END = 240
RATE_START = 5


@lru_cache
def font(size, bold=False):
    files = ('arialbd.ttf','DejaVuSans-Bold.ttf','LiberationSans-Bold.ttf') if bold else (
        'arial.ttf','DejaVuSans.ttf','LiberationSans-Regular.ttf')
    for name in files:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def decimal(number, digits=5):
    return f'{number:.{digits}f}'.replace('.',',')


def rate_frames(run):
    """Draw the two effective learning rates on a fixed linear scale."""
    bounds = (103,1041,81,447)
    x0,x1,y0,y1 = bounds
    ymax = 0.16
    rates = run.effective_rate
    assert max(rates[RATE_START:END+1].flat) < ymax

    def point(step, rate):
        return (x0+(x1-x0)*(step-RATE_START)/(END-RATE_START),y1-(y1-y0)*rate/ymax)

    base = Image.new('RGB',(1078,568),PAPER)
    draw = ImageDraw.Draw(base)
    draw.rectangle((0,0,1077,567),outline='#E1E7E8',width=2)
    draw.text((98,29),'Learning rate hiệu dụng',fill=SLATE,font=font(27,True),anchor='lm')
    draw.rounded_rectangle((698,9,1041,54),radius=10,fill='#F0F2F3')
    for rate in (0,.04,.08,.12,.16):
        _,y = point(RATE_START,rate)
        draw.line((x0,y,x1,y),fill=GRID,width=2)
        draw.text((87,y),decimal(rate,2),fill=SLATE,font=font(22),anchor='rm')
    for step in (5,60,120,180,240):
        x,_ = point(step,0)
        draw.line((x,y0,x,y1),fill='#E7ECEC',width=2)
        draw.text((x,472),str(step),fill=SLATE,font=font(22),anchor='mm')
    draw.line((x0,y0,x0,y1,x1,y1),fill='#7E8E96',width=2)
    draw.text((1041,505),'Lần cập nhật',fill=SLATE,font=font(21),anchor='rm')
    paths = [[point(k,rates[k,i]) for k in range(RATE_START,END+1)] for i in range(2)]

    def image(step):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        draw.text((870,31),f'Bước {step}/{END}',fill=PURPLE,font=font(26,True),anchor='mm')
        for i,(legend_x,color) in enumerate(((104,TEAL),(552,RUST))):
            line = paths[i][:step-RATE_START+1]
            if len(line)>1:
                draw.line(line,fill=color,width=5,joint='curve')
            x,y = line[-1]
            draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=PAPER,width=2)
            draw.line((legend_x,534,legend_x+37,534),fill=color,width=6)
            draw.text((legend_x+50,534),f'w{i+1}: {decimal(rates[step,i])}',fill=color,font=font(27,True),anchor='lm')
        return frame

    return image


def trajectory_frames(x, optimum, run):
    """Draw the real weight path on equal-loss contours of half-MSE."""
    x0,x1,y0,y1=113,1322,15,586
    xmin,xmax,ymin,ymax=-1.08,.63,.48,1.62
    navy,teal,rust=NAVY,'#006D64','#9B4629'

    def point(value):
        wx,wy=value
        return (x0+(x1-x0)*(wx-xmin)/(xmax-xmin),y1-(y1-y0)*(wy-ymin)/(ymax-ymin))

    base=Image.new('RGB',(1388,652),'white')
    draw=ImageDraw.Draw(base)
    draw.rectangle((x0,y0,x1,y1),fill='#FCF3E9',outline='#E3D4C5',width=2)
    hessian = x.T @ x / len(x)
    eigenvalues,axes = np.linalg.eigh(hessian)
    radians = np.linspace(0,2*np.pi,241)
    unit = np.vstack([np.cos(radians),np.sin(radians)])
    for excess in (.018,.045,.085,.145,.225,.33,.46,.62,.82,1.05,1.35):
        radii = np.sqrt(2*excess/eigenvalues)
        curve = [point(p) for p in optimum+(axes@(radii[:,None]*unit)).T]
        segment=[]
        for px,py in curve:
            if x0<=px<=x1 and y0<=py<=y1:
                segment.append((px,py))
            else:
                if len(segment)>1:
                    draw.line(segment,fill='#D6A16B',width=2)
                segment=[]
        if len(segment)>1:
            draw.line(segment,fill='#D6A16B',width=2)
    for tick in (-1,-.5,0,.5):
        px,_=point((tick,0))
        draw.text((px,620),decimal(tick,1),fill=SLATE,font=font(23),anchor='mm')
    for tick in (.5,1.,1.5):
        _,py=point((0,tick))
        draw.text((89,py),decimal(tick,1),fill=SLATE,font=font(23),anchor='rm')
    draw.text((88,44),'w2',fill=SLATE,font=font(24,True),anchor='rm')
    draw.text((1324,620),'w1',fill=SLATE,font=font(24,True),anchor='rm')
    path=[point(w) for w in run.weights[:END+1]]
    start_x,start_y=path[0]
    end_x,end_y=point(optimum)
    draw.text((start_x-44,start_y+55),'Bắt đầu',fill=navy,font=font(29,True),anchor='lm')
    draw.text((end_x+34,end_y+24),'Nghiệm OLS',fill=rust,font=font(29,True),anchor='lm')

    def image(step):
        frame=base.copy()
        draw=ImageDraw.Draw(frame)
        for start,stop,weight in ((0,8,8),(8,48,7),(48,END,4)):
            if step>start:
                draw.line(path[start:min(step,stop)+1],fill=teal,width=weight,joint='curve')
        draw.ellipse((end_x-20,end_y-20,end_x+20,end_y+20),outline=rust,width=4)
        draw.ellipse((end_x-5,end_y-5,end_x+5,end_y+5),fill=rust)
        draw.ellipse((start_x-10,start_y-10,start_x+10,start_y+10),fill='white',outline=navy,width=4)
        if step>0:
            cx,cy=path[step]
            draw.ellipse((cx-8,cy-8,cx+8,cy+8),fill=teal,outline='white',width=2)
        draw.rounded_rectangle((1082,44,1298,91),radius=8,fill='white',outline='#DED2C6',width=2)
        draw.text((1190,69),f'Bước {step:03d} / {END}',fill=navy,font=font(24,True),anchor='mm')
        return frame

    return image


def ffmpeg_command():
    installed = shutil.which('ffmpeg')
    if installed:
        return installed
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError as error:
        raise RuntimeError('Install imageio-ffmpeg or add FFmpeg to PATH.') from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_animation(output, create_frame, stages):
    """Export PNG, MP4 and GIF. Interpolate frame indices, not the training data."""
    ffmpeg=ffmpeg_command()
    create_frame(END).save(output.with_suffix('.png'))
    sample=create_frame(stages[0][1])
    w,h=sample.size
    video=output.with_suffix('.mp4')
    encoder = [ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo',
               '-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate',str(FPS),'-i','pipe:0',
               '-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
    count=int(round(stages[-1][0]*FPS))
    times=[t for t,_ in stages]
    steps=[step for _,step in stages]
    frame_steps=np.rint(np.interp(np.arange(count)/FPS,times,steps)).astype(int)
    with subprocess.Popen(encoder,stdin=subprocess.PIPE) as ff:
        previous=None
        for step in frame_steps:
            if step!=previous:
                pixels=create_frame(int(step)).tobytes()
                previous=step
            ff.stdin.write(pixels)
        ff.stdin.close()
        if ff.wait()!=0:
            raise RuntimeError('FFmpeg could not encode the MP4')
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(video),
                    '-filter_complex','fps=15,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none',
                    '-loop','0',str(output.with_suffix('.gif'))],check=True)


def write_records(output, runs, optimum):
    run=runs['AdaGrad']
    with (output/'adagrad-log.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['update','batch_size','samples_seen','base_rate','gradient1','gradient2',
                         'effective_rate1','effective_rate2','weight1','weight2','loss_half_mse'])
        for i in range(len(run.loss)):
            gradient=run.gradient[i] if i else ('','')
            writer.writerow([i,run.batch_size[i],run.samples_seen[i],run.base_rate[i],*gradient,
                             *run.effective_rate[i],*run.weights[i],run.loss[i]])
    with (output/'optimizer-summary.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['optimizer','updates','samples_seen','final_half_mse','distance_to_ols'])
        writer.writerows(summary(runs,optimum))


def render_all(x,optimum,runs,output_dir='build'):
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    ada=runs['AdaGrad']
    assert np.allclose(ada.base_rate[1:END+1],.10)
    write_records(output,runs,optimum)
    render_animation(output/'adagrad-learning-rate',rate_frames(ada),
                     [(0,5),(.65,5),(3.35,30),(9.7,240),(12.2,240)])
    render_animation(output/'adagrad-trajectory',trajectory_frames(x,optimum,ada),
                     [(0,0),(.70,0),(3,8),(6.5,48),(11.5,240),(13.5,240)])
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='build',help='Directory for PNG, GIF, MP4 and CSV files')
    args=parser.parse_args()
    x, _, optimum, runs = experiment()
    print(render_all(x,optimum,runs,output_dir=args.output).resolve())
