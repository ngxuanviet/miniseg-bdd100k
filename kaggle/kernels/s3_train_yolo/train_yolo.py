# S3: Ultralytics training (Pilot-S). Two concurrent processes on GPU0 / GPU1.
import os, sys, json, time, tarfile, subprocess, shutil, re
T0 = time.time()
WORK = '/kaggle/working'; TMP = '/kaggle/temp'; os.makedirs(TMP, exist_ok=True)
OUT = f'{WORK}/out'; os.makedirs(OUT, exist_ok=True)
ROLE = os.environ.get('PS_ROLE')
JOBS = {  # tag: (weights, imgsz, epochs)
    'y26m_640_teacher': ('yolo26m-seg.pt', 640, 30),
    'y26n_640': ('yolo26n-seg.pt', 640, 15),
    'y11n_640': ('yolo11n-seg.pt', 640, 15),
    'y26n_960': ('yolo26n-seg.pt', 960, 15),
}
QUEUE = {'0': ['y26m_640_teacher'], '1': ['y26n_640', 'y11n_640', 'y26n_960']}
BUDGET_MIN = 100

def find_tar():
    for r, d, f in os.walk('/kaggle/input'):
        if 'pilot_s.tar' in f: return os.path.join(r, 'pilot_s.tar')

def worker(gpu):
    from ultralytics import YOLO
    import numpy as np
    root = f'{TMP}/pilot_s'
    names = ['pedestrian','rider','car','truck','bus','train','motorcycle','bicycle']
    y = f'{root}/yolo'
    for fn in ('data.yaml', 'data_valreport.yaml'):
        t = open(f'{y}/{fn}').read(); t = re.sub(r'^path:.*$', f'path: {y}', t, flags=re.M)
        open(f'{TMP}/{fn}', 'w').write(t)
    for tag in QUEUE[gpu]:
        if (time.time() - T0) / 60 > BUDGET_MIN:
            print('budget exceeded, skip', tag, flush=True); continue
        w, imgsz, ep = JOBS[tag]; res = {'tag': tag, 'weights': w, 'imgsz': imgsz, 'epochs_planned': ep}
        try:
            t1 = time.time()
            m = YOLO(w)
            m.train(data=f'{TMP}/data.yaml', imgsz=imgsz, epochs=ep, seed=42, device=0, workers=2,
                    project=f'{TMP}/runs', name=tag, exist_ok=True, plots=True, verbose=False)
            res['train_min'] = round((time.time() - t1) / 60, 2)
            sd = f'{TMP}/runs/{tag}'
            best = f'{sd}/weights/best.pt'
            import pandas as pd
            df = pd.read_csv(f'{sd}/results.csv'); res['epochs_done'] = int(len(df))
            res['batch_size'] = int(m.trainer.args.batch); res['args_batch'] = m.trainer.args.batch
            del m
            import torch; torch.cuda.empty_cache()
            v = YOLO(best).val(data=f'{TMP}/data_valreport.yaml', imgsz=imgsz, conf=0.001, max_det=100, batch=16, plots=False, device=0, workers=2)
            def pc(arr, idx):
                return {names[int(i)]: float(a) for i, a in zip(idx, arr)}
            idx = list(v.ap_class_index)
            res.update({'mask_map': float(v.seg.map), 'mask_map50': float(v.seg.map50), 'box_map': float(v.box.map), 'box_map50': float(v.box.map50),
                        'mask_ap_per_class': pc(v.seg.maps[idx], idx) if len(v.seg.maps) == len(names) else None,
                        'mask_ap50_per_class': pc(v.seg.all_ap[:, 0], idx) if hasattr(v.seg, 'all_ap') and len(v.seg.all_ap) else None,
                        'box_ap_per_class': pc(v.box.maps[idx], idx) if len(v.box.maps) == len(names) else None,
                        'classes_in_val': [names[i] for i in idx]})
            od = f'{OUT}/{tag}'; os.makedirs(od, exist_ok=True)
            shutil.copy(best, f'{od}/best.pt')
            for f in os.listdir(sd):
                p = f'{sd}/{f}'
                if os.path.isfile(p) and f.endswith(('.csv', '.yaml', '.png')): shutil.copy(p, od)
            res['status'] = 'ok'
        except Exception as e:
            import traceback; traceback.print_exc(); res['status'] = 'failed'; res['error'] = repr(e)[:500]
        json.dump(res, open(f'{OUT}/{tag}_result.json', 'w'), indent=1)
        print('RESULT', json.dumps(res)[:1500], flush=True)

if ROLE:
    worker(ROLE); sys.exit(0)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.225'], check=False)
tar = find_tar(); print('tar', tar, flush=True)
with tarfile.open(tar) as t: t.extractall(TMP)
print(os.listdir(TMP), flush=True)
ps = []
for g in ('0', '1'):
    env = dict(os.environ, PS_ROLE=g, CUDA_VISIBLE_DEVICES=g)
    ps.append(subprocess.Popen([sys.executable, __file__], env=env))
for p in ps: p.wait()
import torch
json.dump({'torch': torch.__version__, 'total_min': round((time.time() - T0) / 60, 2)}, open(f'{OUT}/kernel_info.json', 'w'))
shutil.rmtree(f'{TMP}/pilot_s', ignore_errors=True)
