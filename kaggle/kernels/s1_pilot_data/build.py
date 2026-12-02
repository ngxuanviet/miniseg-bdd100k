# S1: build Pilot-S dataset from BDD100K 10k (ins_seg RLE) -> COCO / YOLO-seg / RF-DETR layouts + QC
import os, sys, json, random, time, shutil, collections, subprocess, tarfile
T0 = time.time(); TIMEBOX = 40 * 60
def el(): return round(time.time() - T0, 1)
try:
    import cv2
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'opencv-python-headless'], check=False); import cv2
try:
    from pycocotools import mask as mu
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycocotools'], check=False); from pycocotools import mask as mu
import numpy as np
from PIL import Image

OUT = '/kaggle/working/pilot_s'; os.makedirs(OUT, exist_ok=True)
R = {'versions': {'numpy': np.__version__, 'cv2': cv2.__version__}}
NAMES = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
NAME2ID = {n: i for i, n in enumerate(NAMES)}
ALIAS = {'person': 'pedestrian', 'motor': 'motorcycle', 'bike': 'bicycle'}
RARE = {'rider': 30, 'motorcycle': 30, 'bicycle': 30, 'train': 10}

inp = '/kaggle/input'
def find(suffix):
    for root, dirs, files in os.walk(inp):
        if root.endswith(suffix): return root
imgdir = {s: find(f'images/10k/{s}') for s in ['train', 'val', 'test']}
bmdir = {s: find(f'ins_seg/bitmasks/{s}') for s in ['train', 'val']}
rlef = {}
for root, _, files in os.walk(inp):
    for f in files:
        if f.startswith('ins_seg_') and f.endswith('.json') and root.endswith('rles'):
            rlef[f[8:-5]] = os.path.join(root, f)
R['paths'] = {'img': imgdir, 'bm': bmdir, 'rle': rlef}
print(R['paths'], flush=True)

# ---------- load labels, inspect structure ----------
frames = {}
for s in ['train', 'val']:
    d = json.load(open(rlef[s]))
    print(s, type(d), len(d), flush=True)
    if isinstance(d, dict):
        print('dict keys', list(d.keys())[:10]); d = d.get('frames', d.get('data', d))
    f0 = d[0]
    print('frame keys', list(f0.keys()))
    l0 = f0['labels'][0]
    print('label keys', list(l0.keys()))
    print('label0', json.dumps({k: (v if k != 'rle' else {kk: (str(vv)[:60]) for kk, vv in v.items()}) for k, v in l0.items()})[:600], flush=True)
    R[f'struct_{s}'] = {'n_frames': len(d), 'frame_keys': list(f0.keys()), 'label_keys': list(l0.keys()),
                        'label0_preview': json.dumps({k: (v if k != 'rle' else {kk: str(vv)[:40] for kk, vv in v.items()}) for k, v in l0.items()})[:500]}
    frames[s] = {os.path.splitext(os.path.basename(fr['name']))[0]: fr for fr in d}
    cats = collections.Counter(l.get('category') for fr in d for l in (fr.get('labels') or []))
    R[f'struct_{s}']['raw_category_counts'] = dict(cats)
    print(s, 'categories', dict(cats), flush=True)

def lab_cls(l):
    c = l.get('category'); c = ALIAS.get(c, c)
    return NAME2ID.get(c)

def img_stems(s): return sorted(os.path.splitext(f)[0] for f in os.listdir(imgdir[s]))

# ---------- sampling ----------
rng = random.Random(42)
tr_all = img_stems('train'); va_all = img_stems('val'); te_all = img_stems('test')
R['n_pool'] = {'train': len(tr_all), 'val': len(va_all), 'test': len(te_all)}
def classes_in(stem, s):
    fr = frames[s].get(stem); out = set()
    for l in (fr or {}).get('labels') or []:
        c = lab_cls(l)
        if c is not None: out.add(NAMES[c])
    return out
cls_idx = {n: [] for n in RARE}
for st in tr_all:
    for n in classes_in(st, 'train') & set(RARE): cls_idx[n].append(st)
train_sel = []; seen = set()
# rarest first
for n in sorted(RARE, key=lambda n: len(cls_idx[n])):
    cand = [x for x in cls_idx[n] if x not in seen]; rng.shuffle(cand)
    already = sum(1 for x in train_sel if n in classes_in(x, 'train'))
    for x in cand[:max(0, RARE[n] - already)]:
        train_sel.append(x); seen.add(x)
R['rare_boost_selected'] = len(train_sel); R['rare_pool_sizes'] = {n: len(v) for n, v in cls_idx.items()}
rest = [x for x in tr_all if x not in seen]; rng.shuffle(rest)
train_sel += rest[:500 - len(train_sel)]; rest = rest[500 - len(train_sel) + len(train_sel) - len(train_sel):]
train_set = set(train_sel)
rest = [x for x in tr_all if x not in train_set]; rng.shuffle(rest)
tune_sel = rest[:100]
calib_sel = rng.sample(train_sel, 100)
vrest = list(va_all); rng.shuffle(vrest)
val_sel = vrest[:200]; pilot_sel = vrest[200:250]
unl_sel = rng.sample(te_all, 1000)
SPL = {'train': (train_sel, 'train'), 'tune': (tune_sel, 'train'), 'val': (val_sel, 'val'), 'pilot': (pilot_sel, 'val')}
SRC = {'calib': ('train', calib_sel), 'unlabeled': ('test', unl_sel)}
for k, (v, _) in SPL.items(): SPL[k] = (sorted(v), SPL[k][1])
calib_sel = sorted(calib_sel); unl_sel = sorted(unl_sel)
assert len(set(SPL['train'][0]) & set(SPL['tune'][0])) == 0 and len(set(SPL['val'][0]) & set(SPL['pilot'][0])) == 0
R['split_sizes'] = {k: len(v[0]) for k, v in SPL.items()}; R['split_sizes'].update(calib=len(calib_sel), unlabeled=len(unl_sel))
print('sampling done', R['split_sizes'], el(), flush=True)

# ---------- copy images ----------
def mkdir(*p):
    d = os.path.join(OUT, *p); os.makedirs(d, exist_ok=True); return d
def link(src, dst):
    if os.path.exists(dst): return
    try: os.link(src, dst)
    except Exception: shutil.copy2(src, dst)
for sp, (stems, src) in SPL.items():
    d = mkdir('images', sp)
    for st in stems: shutil.copy2(os.path.join(imgdir[src], st + '.jpg'), os.path.join(d, st + '.jpg'))
d = mkdir('images', 'calib')
for st in calib_sel: link(os.path.join(OUT, 'images', 'train', st + '.jpg'), os.path.join(d, st + '.jpg'))
d = mkdir('images', 'unlabeled')
for st in unl_sel: shutil.copy2(os.path.join(imgdir['test'], st + '.jpg'), os.path.join(d, st + '.jpg'))
print('images copied', el(), flush=True)

# ---------- conversion helpers ----------
def get_rle(l):
    r = l['rle']; c = r['counts']; sz = r['size']
    if isinstance(c, list): return mu.frPyObjects({'counts': c, 'size': sz}, sz[0], sz[1])
    if isinstance(c, str): c = c.encode()
    return {'counts': c, 'size': list(sz)}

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

def raster(poly, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1); return m

def bucket(a): return 'small' if a < 32 ** 2 else ('medium' if a < 96 ** 2 else 'large')

stats = {}; ious = []; ious_by_split = {}
deg = collections.Counter(); multipart = collections.Counter(); crowd_skipped = collections.Counter()
viz_pool = {}; qc_time_hit = False
for sp, (stems, src) in SPL.items():
    cnt = collections.Counter(); imgcnt = collections.Counter(); size = collections.Counter(); crowd = collections.Counter()
    coco = {'info': {'description': f'Pilot-S {sp}'}, 'licenses': [], 'images': [], 'annotations': [],
            'categories': [{'id': i + 1, 'name': n, 'supercategory': 'object'} for i, n in enumerate(NAMES)]}
    ld = mkdir('yolo', 'labels', sp); idr = mkdir('yolo', 'images', sp)
    aid = 1; empty_imgs = 0; bad_decode = 0; zero_area = 0; unk = 0; ious_by_split[sp] = []
    for ii, st in enumerate(stems):
        fr = frames[src].get(st); H = W = None
        im = Image.open(os.path.join(OUT, 'images', sp, st + '.jpg')); W, H = im.size
        coco['images'].append({'id': ii + 1, 'file_name': st + '.jpg', 'width': W, 'height': H})
        link(os.path.join(OUT, 'images', sp, st + '.jpg'), os.path.join(idr, st + '.jpg'))
        lines = []; present = set(); kept = 0
        for l in (fr or {}).get('labels') or []:
            c = lab_cls(l)
            if c is None: unk += 1; continue
            if 'rle' not in l: continue
            rle = get_rle(l)
            if rle['size'] != [H, W]: bad_decode += 1; continue
            m = mu.decode(rle)
            if m.shape != (H, W): bad_decode += 1; continue
            area = float(mu.area(rle))
            if area <= 0: zero_area += 1; continue
            isc = bool((l.get('attributes') or {}).get('crowd', False))
            x, y, w, h = [float(v) for v in mu.toBbox(rle)]
            seg = {'counts': rle['counts'].decode() if isinstance(rle['counts'], bytes) else rle['counts'], 'size': [H, W]}
            coco['annotations'].append({'id': aid, 'image_id': ii + 1, 'category_id': c + 1, 'segmentation': seg,
                                        'bbox': [x, y, w, h], 'area': area, 'iscrowd': int(isc)})
            aid += 1; cnt[NAMES[c]] += 1; present.add(NAMES[c]); size[bucket(area)] += 1
            if isc: crowd[NAMES[c]] += 1; crowd_skipped[sp] += 1; continue   # crowd not exported to YOLO
            poly, npart = mask_to_poly(m)
            if poly is None or len(poly) < 3: deg[sp] += 1; continue
            pm = None
            nrm = poly / np.array([W, H]); nrm = np.clip(nrm, 0, 1)
            pm = raster(np.round(nrm * np.array([W, H])), H, W)
            if pm.sum() < 4: deg[sp] += 1; continue
            if npart > 1: multipart[sp] += 1
            inter = float((pm & m).sum()); uni = float((pm | m).sum()); iou = inter / uni if uni else 0.0
            ious.append(iou); ious_by_split[sp].append(iou)
            lines.append(f'{c} ' + ' '.join(f'{v:.6f}' for v in nrm.reshape(-1))); kept += 1
            if sp in ('train', 'val', 'pilot', 'tune') and len(viz_pool.get(sp, [])) < 40 and ii % 7 == 0:
                pass
        for n in present: imgcnt[n] += 1
        if not lines: empty_imgs += 1
        open(os.path.join(ld, st + '.txt'), 'w').write('\n'.join(lines) + ('\n' if lines else ''))
    mkdir('coco'); json.dump(coco, open(os.path.join(OUT, 'coco', sp + '.json'), 'w'))
    stats[sp] = {'n_images': len(stems), 'n_instances': int(sum(cnt.values())), 'instances_per_class': {n: cnt.get(n, 0) for n in NAMES},
                 'images_with_class': {n: imgcnt.get(n, 0) for n in NAMES}, 'size_counts': dict(size), 'crowd_per_class': dict(crowd),
                 'images_without_yolo_instances': empty_imgs, 'bad_decode': bad_decode, 'zero_area': zero_area, 'unknown_category': unk}
    print(sp, stats[sp], el(), flush=True)
R['stats'] = stats
ia = np.array(ious) if ious else np.array([0.0])
R['yolo_fidelity'] = {'n': len(ious), 'mean_iou': float(ia.mean()), 'min_iou': float(ia.min()), 'p5_iou': float(np.percentile(ia, 5)),
                      'p1_iou': float(np.percentile(ia, 1)), 'n_below_0.8': int((ia < 0.8).sum()), 'n_below_0.9': int((ia < 0.9).sum()),
                      'per_split_mean': {k: (float(np.mean(v)) if v else None) for k, v in ious_by_split.items()},
                      'degenerate_dropped': dict(deg), 'multipart_merged': dict(multipart), 'crowd_not_exported_to_yolo': dict(crowd_skipped),
                      'method': f'external contours (CHAIN_APPROX_SIMPLE), top {MAXPARTS} parts by area, merged with ultralytics merge_multi_segment; holes ignored; crowd skipped'}
print(R['yolo_fidelity'], el(), flush=True)

# COCO decode verification via pycocotools
from pycocotools.coco import COCO
chk = {}
for sp in SPL:
    c = COCO(os.path.join(OUT, 'coco', sp + '.json')); bad = 0
    for a in c.dataset['annotations'][:300]:
        mm = c.annToMask(a)
        if mm.shape != (720, 1280): bad += 1
    chk[sp] = {'n_ann': len(c.dataset['annotations']), 'bad_shape_in_first300': bad}
R['coco_decode_check'] = chk

# yaml
yd = os.path.join(OUT, 'yolo')
body = "path: .\ntrain: images/train\n%s\nnames:\n" + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES))
open(os.path.join(yd, 'data.yaml'), 'w').write(body % 'val: images/tune   # val frozen for reporting; use data_valreport.yaml for final eval')
open(os.path.join(yd, 'data_valreport.yaml'), 'w').write(body % 'val: images/val')

# rfdetr layout
for out_sp, sp in [('train', 'train'), ('valid', 'tune'), ('test', 'val')]:
    d = mkdir('rfdetr', out_sp)
    for st in SPL[sp][0]: link(os.path.join(OUT, 'images', sp, st + '.jpg'), os.path.join(d, st + '.jpg'))
    shutil.copy2(os.path.join(OUT, 'coco', sp + '.json'), os.path.join(d, '_annotations.coco.json'))
print('layouts done', el(), flush=True)

# ---------- QC (b): RLE vs PNG bitmask on 50 val images ----------
try:
    qr = random.Random(7); sel = qr.sample(SPL['val'][0], 50); inst_ok = 0; pix = []; inst_iou = []; cls_ok = 0; cls_tot = 0; cnt_diff = []
    for st in sel:
        a = np.array(Image.open(os.path.join(bmdir['val'], st + '.png')))
        iid = a[..., 2].astype(np.int32) * 256 + a[..., 3]; cat = a[..., 0]
        ids = [i for i in np.unique(iid) if i != 0]
        labs = [l for l in frames['val'][st].get('labels') or [] if lab_cls(l) is not None and 'rle' in l]
        cnt_diff.append(len(labs) - len(ids))
        union_r = np.zeros(iid.shape, bool)
        for l in labs:
            m = mu.decode(get_rle(l)).astype(bool); union_r |= m
            vals = iid[m]; vals = vals[vals != 0]
            if len(vals) == 0: inst_iou.append(0.0); continue
            best = np.bincount(vals).argmax(); bm = iid == best
            inst_iou.append(float((m & bm).sum() / max(1, (m | bm).sum())))
            cls_tot += 1; cl = np.bincount(cat[m][cat[m] > 0]).argmax() if (cat[m] > 0).any() else -1
            cls_ok += int(cl == lab_cls(l) + 1)
        ub = iid != 0; pix.append(float((union_r & ub).sum() / max(1, (union_r | ub).sum())))
    ii_ = np.array(inst_iou)
    R['rle_vs_bitmask_50val'] = {'n_images': 50, 'union_pixel_iou_mean': float(np.mean(pix)), 'union_pixel_iou_min': float(np.min(pix)),
        'instance_count_diff(rle-png)': {'mean': float(np.mean(cnt_diff)), 'n_images_nonzero': int(sum(1 for d in cnt_diff if d != 0))},
        'per_instance_iou_mean': float(ii_.mean()), 'per_instance_iou_min': float(ii_.min()), 'per_instance_below_0.9': int((ii_ < 0.9).sum()),
        'n_instances': len(ii_), 'class_match_frac': cls_ok / max(1, cls_tot)}
except Exception as e:
    R['rle_vs_bitmask_50val'] = {'error': repr(e)}
print(R['rle_vs_bitmask_50val'], el(), flush=True)

# ---------- QC (d): viz ----------
vd = mkdir('viz'); rs = random.Random(3)
rng_col = np.random.RandomState(1); COL = rng_col.randint(60, 255, (8, 3))
vsel = [('train', 4), ('val', 4), ('tune', 2), ('pilot', 2)]; k = 0
for sp, n in vsel:
    with_rare = [s for s in SPL[sp][0] if classes_in(s, SPL[sp][1]) & {'rider', 'motorcycle', 'bicycle', 'bus', 'truck'}]
    pick = rs.sample(with_rare, min(n // 2 + 1, len(with_rare))) + rs.sample(SPL[sp][0], n)
    pick = list(dict.fromkeys(pick))[:n]
    coco = json.load(open(os.path.join(OUT, 'coco', sp + '.json'))); byname = {i['id']: i for i in coco['images']}
    anns = collections.defaultdict(list)
    for a in coco['annotations']: anns[a['image_id']].append(a)
    nm2id = {i['file_name'][:-4]: i['id'] for i in coco['images']}
    for st in pick:
        img = cv2.imread(os.path.join(OUT, 'images', sp, st + '.jpg')); ov = img.copy()
        for a in anns[nm2id[st]]:
            m = mu.decode(a['segmentation']).astype(bool); col = COL[a['category_id'] - 1].tolist()
            ov[m] = (0.45 * ov[m] + 0.55 * np.array(col)).astype(np.uint8)
        for a in anns[nm2id[st]]:
            x, y, w, h = [int(v) for v in a['bbox']]
            if w * h > 32 * 32: cv2.putText(ov, NAMES[a['category_id'] - 1], (x, max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ov = cv2.resize(ov, (960, 540)); cv2.imwrite(os.path.join(vd, f'{sp}_{st}.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 80]); k += 1
R['n_viz'] = k

# ---------- tar ----------
R['elapsed_s_before_tar'] = el()
with tarfile.open('/kaggle/working/pilot_s.tar', 'w') as tf: tf.add(OUT, arcname='pilot_s')
R['tar_size_mb'] = round(os.path.getsize('/kaggle/working/pilot_s.tar') / 1e6, 1)
R['n_files_in_pilot_s'] = sum(len(f) for _, _, f in os.walk(OUT))
R['elapsed_s'] = el()
json.dump(R, open('/kaggle/working/s1_report.json', 'w'), indent=1, default=str)
# keep output small in file count: remove the expanded tree (tar holds everything), keep viz + report
shutil.copytree(vd, '/kaggle/working/viz', dirs_exist_ok=True)
shutil.rmtree(OUT)
print('DONE', el(), flush=True)
