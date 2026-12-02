# S0/S1 check: GPU availability + BDD100K 10k images / ins_seg labels integrity
import os, json, subprocess, collections, random, time
t0=time.time(); R={}
try: R['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=30).stdout.strip() or 'NO_GPU'
except Exception as e: R['nvidia_smi']=f'ERR {e}'
R['cpu_count']=os.cpu_count()
# locate dirs
inp='/kaggle/input'; R['input_tree']={}
for root,dirs,files in os.walk(inp):
    depth=root[len(inp):].count('/')
    if depth<=6 and (files or depth<=3):
        R['input_tree'][root]={'n_files':len(files),'sample':sorted(files)[:3],'n_dirs':len(dirs)}
    if depth>=6: dirs[:]=[]
def find(suffix):
    for root,dirs,files in os.walk(inp):
        if root.endswith(suffix): return root
img={s:find(f'images/10k/{s}') for s in ['train','val','test']}
bm={s:find(f'ins_seg/bitmasks/{s}') for s in ['train','val']}
R['paths']={'img':img,'bitmasks':bm}
ls=lambda d: sorted(os.listdir(d)) if d else []
for s in img: R[f'n_img_{s}']=len(ls(img[s]))
for s in bm: R[f'n_mask_{s}']=len(ls(bm[s]))
# matching
for s in ['train','val']:
    im={os.path.splitext(f)[0] for f in ls(img[s])}; mk={os.path.splitext(f)[0] for f in ls(bm[s])}
    R[f'{s}_masks_without_img']=len(mk-im); R[f'{s}_imgs_without_mask']=len(im-mk)
# json labels?
R['json_files']=[os.path.join(r,f) for r,_,fs in os.walk(inp) for f in fs if f.endswith('.json')][:20]
# decode sample bitmasks: R=category, G=attributes, B*256+A=instance id
import numpy as np
from PIL import Image
CAT={1:'pedestrian',2:'rider',3:'car',4:'truck',5:'bus',6:'train',7:'motorcycle',8:'bicycle'}
for s in ['val','train']:
    files=ls(bm[s]); random.seed(0); smp=files if s=='val' else random.sample(files,min(1000,len(files)))
    cls=collections.Counter(); shapes=collections.Counter(); bad=0; ninst=0; areas=[]
    for f in smp:
        a=np.array(Image.open(os.path.join(bm[s],f)))
        shapes[str(a.shape)]+=1
        if a.ndim!=3 or a.shape[2]!=4: bad+=1; continue
        inst=a[...,2].astype(np.int32)*256+a[...,3]
        for iid in np.unique(inst):
            if iid==0: continue
            m=inst==iid; c=int(np.bincount(a[...,0][m]).argmax()); cls[CAT.get(c,f'unk{c}')]+=1; ninst+=1; areas.append(int(m.sum()))
    ar=np.array(areas) if areas else np.array([0])
    R[f'{s}_sampled_masks']=len(smp); R[f'{s}_bad_masks']=bad; R[f'{s}_shapes']=dict(shapes)
    R[f'{s}_instances']=ninst; R[f'{s}_class_counts']=dict(cls)
    R[f'{s}_area_small_lt32sq']=float((ar<32*32).mean()); R[f'{s}_area_medium']=float(((ar>=32*32)&(ar<96*96)).mean())
# image resolution sample
sz=collections.Counter(Image.open(os.path.join(img['val'],f)).size for f in ls(img['val'])[:200]); R['val_img_sizes_sample']={str(k):v for k,v in sz.items()}
R['elapsed_s']=round(time.time()-t0,1)
json.dump(R,open('/kaggle/working/s0_report.json','w'),indent=1,default=str); print(json.dumps(R,indent=1,default=str)[:6000])
