# S5: pseudo-labels from teachers + short KD (student yolo26n-seg @640, 15 ep). GPU0: yolo teacher chain; GPU1: RF-DETR teacher chain.
import os, sys, json, time, tarfile, subprocess, shutil, re, glob, collections
T0 = time.time()
TMP = '/kaggle/temp'; os.makedirs(TMP, exist_ok=True)
OUT = '/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)
ROLE = os.environ.get('PS_ROLE'); RUN = ('1',)
NAMES = ['pedestrian','rider','car','truck','bus','train','motorcycle','bicycle']
CHAINS = {'0': dict(teacher='y26m_640_teacher', kd='y26n_640_kd_y26m', kind='yolo'),
          '1': dict(teacher='rfdetr_seg_m_teacher', kd='y26n_640_kd_rfdetr', kind='rfdetr')}
import numpy as np, cv2
from pycocotools import mask as mu
def min_index(a1, a2):
    d = ((a1[:, None, :] - a2[None, :, :]) ** 2).sum(-1)
    return np.unravel_index(np.argmin(d), d.shape)

def merge_multi_segment(segments):  # same algorithm as ultralytics.data.converter.merge_multi_segment
    s = []; segments = [np.array(i).reshape(-1, 2) for i in segments]
    idx_list = [[] for _ in range(len(segments))]
    for i in range(1, len(segments)):
        i1, i2 = min_index(segments[i - 1], segments[i]); idx_list[i - 1].append(i1); idx_list[i].append(i2)
    for k in range(2):
        if k == 0:
            for i, idx in enumerate(idx_list):
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]; segments[i] = segments[i][::-1, :]
                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                if i in {0, len(idx_list) - 1}: s.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]; s.append(segments[i][idx[0]:idx[1] + 1])
        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in {0, len(idx_list) - 1}:
                    idx = idx_list[i]; nidx = abs(idx[1] - idx[0]); s.append(segments[i][nidx:])
    return s

MAXPARTS = 12
def mask_to_poly(m):
    """returns Nx2 float pixel polygon (merged parts) or None if degenerate"""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c.reshape(-1, 2) for c in cs if len(c) >= 3]
    if not cs: return None, 0
    cs = sorted(cs, key=lambda c: -cv2.contourArea(c.astype(np.int32)))[:MAXPARTS]
    nparts = len(cs)
    if nparts == 1: return cs[0].astype(np.float64), 1
    # order parts by position to keep connecting lines short
    seg = merge_multi_segment([c.astype(np.float64) for c in cs])
    return np.concatenate(seg, axis=0), nparts

MAXPARTS = 12
def mask_to_poly(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c.reshape(-1, 2) for c in cs if len(c) >= 3]
    if not cs: return None
    cs = sorted(cs, key=lambda c: -cv2.contourArea(c.astype(np.int32)))[:MAXPARTS]
    if len(cs) == 1: return cs[0].astype(np.float64)
    return np.concatenate(merge_multi_segment([c.astype(np.float64) for c in cs]), axis=0)

def enc(m):
    r = mu.encode(np.asfortranarray(m.astype(np.uint8))); r['counts'] = r['counts'].decode(); return r

def find_file(name, under=None):
    for r, d, f in os.walk('/kaggle/input'):
        if name in f and (under is None or under in r): return os.path.join(r, name)

def predict_yolo(wpath, files, gpu_dev=0):
    from ultralytics import YOLO
    m = YOLO(wpath); out = {}
    for i in range(0, len(files), 8):
        for r in m.predict(files[i:i+8], imgsz=640, conf=0.05, max_det=100, retina_masks=True, device=gpu_dev, verbose=False):
            k = os.path.basename(r.path)[:-4]; L = []
            if r.masks is not None:
                md = r.masks.data.cpu().numpy() > 0.5
                for j in range(len(r.boxes)):
                    L.append({'c': int(r.boxes.cls[j]), 's': float(r.boxes.conf[j]), 'rle': enc(md[j])})
            out[k] = L
    return out

def predict_rfdetr(wpath, files):
    import rfdetr
    from PIL import Image
    m = rfdetr.RFDETR.from_checkpoint(wpath, trust_checkpoint=True)
    cn = getattr(m, 'class_names', None); print('class_names', cn, flush=True)
    def cname(cid):
        if isinstance(cn, dict): return cn.get(cid, cn.get(str(cid)))
        if isinstance(cn, (list, tuple)) and 0 <= cid < len(cn): return cn[cid]
        return None
    out = {}; seen = collections.Counter()
    for f in files:
        k = os.path.basename(f)[:-4]; det = m.predict(Image.open(f).convert('RGB'), threshold=0.05); L = []
        if det.mask is not None:
            for j in range(len(det.xyxy)):
                cid = int(det.class_id[j]); seen[cid] += 1
                nm = cname(cid); c = NAMES.index(nm) if nm in NAMES else cid - 1
                if 0 <= c < 8: L.append({'c': c, 's': float(det.confidence[j]), 'rle': enc(det.mask[j])})
        L.sort(key=lambda d: -d['s']); out[k] = L[:100]
    print('class_id seen', dict(seen), flush=True)
    return out

def analyse(preds, coco_tune, tune_ids):
    # greedy match by score, same class, mask IoU>=0.5; TP flag independent of threshold (prefix property)
    gt = collections.defaultdict(list)
    for a in coco_tune['annotations']: gt[a['image_id']].append(a)
    rows = []  # (score, tp, cls)
    ngt = collections.Counter()
    for a in coco_tune['annotations']: ngt[a['category_id'] - 1] += 1
    for k, iid in ((k, tune_ids[k]) for k in preds):
        P = sorted(preds[k], key=lambda d: -d['s']); G = gt[iid]
        if not P: continue
        used = set()
        if G:
            ious = mu.iou([p['rle'] for p in P], [g['segmentation'] for g in G], [0] * len(G))
        for pi, p in enumerate(P):
            tp = 0
            if G:
                best, bj = 0.5 - 1e-9, -1
                for gj, g in enumerate(G):
                    if gj in used or g['category_id'] - 1 != p['c']: continue
                    if ious[pi, gj] > best: best, bj = ious[pi, gj], gj
                if bj >= 0: used.add(bj); tp = 1
            rows.append((p['s'], tp, p['c']))
    rows.sort(key=lambda r: -r[0]); s = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows]); cl = np.array([r[2] for r in rows])
    NG = sum(ngt.values()); sweep = []
    for th in np.round(np.arange(0.05, 0.96, 0.01), 2):
        sel = s >= th; n = int(sel.sum()); tp = int(t[sel].sum())
        sweep.append({'th': float(th), 'n_pred': n, 'tp': tp, 'precision': tp / n if n else None, 'recall': tp / NG,
                      'recall_per_class': {NAMES[c]: (int(t[sel & (cl == c)].sum()) / ngt[c] if ngt[c] else None) for c in range(8)}})
    ok = [x for x in sweep if x['precision'] is not None and x['precision'] >= 0.90 and x['n_pred'] >= 20]
    if ok: chosen = ok[0]; reached = True
    else:
        cand = [x for x in sweep if x['precision'] is not None and x['n_pred'] >= 20]
        chosen = max(cand, key=lambda x: x['precision']); reached = False
    # ECE 10 bins over score>=0.05
    bins = np.linspace(0, 1, 11); ece = 0.0; bl = []
    for b in range(10):
        sel = (s >= bins[b]) & (s < bins[b + 1] + (1e-9 if b == 9 else 0))
        if sel.sum(): conf = float(s[sel].mean()); acc = float(t[sel].mean()); ece += sel.sum() / len(s) * abs(conf - acc); bl.append({'bin': b, 'n': int(sel.sum()), 'mean_score': conf, 'acc': acc})
    return {'sweep': sweep, 'chosen': chosen, 'precision_0.90_reached': reached, 'ece_10bins': float(ece), 'ece_bins': bl,
            'n_gt_tune': int(NG), 'gt_per_class': {NAMES[c]: int(ngt[c]) for c in range(8)}, 'n_pred_ge_0.05': int(len(s))}

def write_pseudo(preds, th, ldir, stats):
    os.makedirs(ldir, exist_ok=True); cnt = collections.Counter(); n_img_empty = 0; total = 0
    for k, P in preds.items():
        lines = []
        for p in P:
            if p['s'] < th: continue
            m = mu.decode(p['rle']); h, w = m.shape; poly = mask_to_poly(m)
            if poly is None or len(poly) < 3: continue
            poly = poly / np.array([w, h]); poly = np.clip(poly, 0, 1)
            lines.append(str(p['c']) + ' ' + ' '.join(f'{v:.6f}' for v in poly.reshape(-1))); cnt[NAMES[p['c']]] += 1
        open(f'{ldir}/{k}.txt', 'w').write('\n'.join(lines) + ('\n' if lines else ''))
        total += len(lines); n_img_empty += (len(lines) == 0)
    stats.update({'n_pseudo_instances': total, 'per_class': dict(cnt), 'n_images': len(preds), 'mean_per_image': total / max(len(preds), 1), 'images_with_zero': n_img_empty})

def worker(g):
    ch = CHAINS[g]; tag = ch['kd']; res = {'tag': tag, 'teacher': ch['teacher']}; od = f'{OUT}/{tag}'; os.makedirs(od, exist_ok=True)
    try:
        root = f'{TMP}/pilot_s'; y = f'{root}/yolo'
        coco = json.load(open(f'{root}/coco/tune.json')); tune_ids = {fi['file_name'][:-4]: fi['id'] for fi in coco['images']}
        tfiles = sorted(glob.glob(f'{root}/images/tune/*.jpg')); ufiles = sorted(glob.glob(f'{root}/images/unlabeled/*.jpg'))
        t1 = time.time()
        if ch['kind'] == 'yolo':
            w = find_file('best.pt', ch['teacher']); print('weights', w, flush=True)
            pt = predict_yolo(w, tfiles); pu = predict_yolo(w, ufiles)
        else:
            w = find_file('checkpoint_best_total.pth', ch['teacher']); print('weights', w, flush=True)
            pt = predict_rfdetr(w, tfiles); pu = predict_rfdetr(w, ufiles)
        res['predict_min'] = round((time.time() - t1) / 60, 2)
        an = analyse(pt, coco, tune_ids); res['analysis'] = an
        th = an['chosen']['th']; res['threshold'] = th
        ps = {}; write_pseudo(pu, th, f'{y}/labels/pseudo', ps); res['pseudo'] = ps
        ts = {}; write_pseudo(pt, th, f'{TMP}/tune_pseudo_labels_tmp', ts); res['tune_pred_stats_at_threshold'] = ts
        os.makedirs(f'{y}/images/pseudo', exist_ok=True)
        for f in ufiles: shutil.copy(f, f'{y}/images/pseudo/')
        # save pseudo labels (small txt) as artifact
        shutil.make_archive(f'{od}/pseudo_labels', 'gztar', f'{y}/labels/pseudo')
        json.dump(res, open(f'{OUT}/{tag}_result.json', 'w'), indent=1, default=str)
        # KD training: train500 + pseudo1000, same hyperparameters as baseline
        for fn in ('data.yaml', 'data_valreport.yaml'):
            t = open(f'{y}/{fn}').read(); t = re.sub(r'^path:.*$', f'path: {y}', t, flags=re.M)
            if fn == 'data.yaml': t = t.replace('train: images/train', 'train: [images/train, images/pseudo]')
            open(f'{TMP}/{tag}_{fn}', 'w').write(t)
        from ultralytics import YOLO
        t1 = time.time(); m = YOLO('yolo26n-seg.pt')
        m.train(data=f'{TMP}/{tag}_data.yaml', imgsz=640, epochs=15, seed=42, device=0, workers=2, project=f'{TMP}/runs', name=tag, exist_ok=True, plots=True, verbose=False)
        res['train_min'] = round((time.time() - t1) / 60, 2); sd = f'{TMP}/runs/{tag}'
        import pandas as pd
        res['epochs_done'] = int(len(pd.read_csv(f'{sd}/results.csv'))); res['batch_size'] = int(m.trainer.args.batch)
        best = f'{sd}/weights/best.pt'; del m
        import torch; torch.cuda.empty_cache()
        v = YOLO(best).val(data=f'{TMP}/{tag}_data_valreport.yaml', imgsz=640, conf=0.001, max_det=100, batch=16, plots=False, device=0, workers=2)
        idx = list(v.ap_class_index)
        pc = lambda arr: {NAMES[int(i)]: float(a) for i, a in zip(idx, arr)}
        res.update({'mask_map': float(v.seg.map), 'mask_map50': float(v.seg.map50), 'box_map': float(v.box.map), 'box_map50': float(v.box.map50),
                    'mask_ap_per_class': pc(v.seg.maps[idx]), 'box_ap_per_class': pc(v.box.maps[idx])})
        shutil.copy(best, f'{od}/best.pt')
        for f in os.listdir(sd):
            if os.path.isfile(f'{sd}/{f}') and f.endswith(('.csv', '.yaml', '.png')): shutil.copy(f'{sd}/{f}', od)
        res['status'] = 'ok'
    except Exception as e:
        import traceback; traceback.print_exc(); res['status'] = 'failed'; res['error'] = repr(e)[:600]
    json.dump(res, open(f'{OUT}/{tag}_result.json', 'w'), indent=1, default=str)
    print('RESULT', json.dumps({k: v for k, v in res.items() if k != 'analysis'}, default=str)[:3000], flush=True)

if ROLE:
    worker(ROLE); sys.exit(0)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.225', 'rfdetr[train,loggers]==1.12.1'], capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:], flush=True)
tar = find_file('pilot_s.tar'); print('tar', tar, flush=True)
with tarfile.open(tar) as t: t.extractall(TMP)
ps = [subprocess.Popen([sys.executable, __file__], env=dict(os.environ, PS_ROLE=g, CUDA_VISIBLE_DEVICES=g)) for g in RUN]
for p in ps: p.wait()
json.dump({'total_min': round((time.time() - T0) / 60, 2)}, open(f'{OUT}/kernel_info.json', 'w'))
shutil.rmtree(f'{TMP}/pilot_s', ignore_errors=True)
