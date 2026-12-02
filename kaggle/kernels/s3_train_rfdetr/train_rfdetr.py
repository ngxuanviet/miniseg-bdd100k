# S3: RF-DETR seg training (Pilot-S). Nano on GPU0, Medium on GPU1 concurrently.
import os, sys, json, time, tarfile, subprocess, shutil, glob
T0 = time.time()
TMP = '/kaggle/temp'; os.makedirs(TMP, exist_ok=True)
OUT = '/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)
ROLE = os.environ.get('PS_ROLE')
JOBS = {'0': ('rfdetr_seg_n', 'RFDETRSegNano', 15), '1': ('rfdetr_seg_m_teacher', 'RFDETRSegMedium', 30)}

def worker(g):
    tag, cls, ep = JOBS[g]; res = {'tag': tag, 'class': cls, 'epochs_planned': ep}
    try:
        import rfdetr, torch
        res['rfdetr'] = rfdetr.__version__ if hasattr(rfdetr, '__version__') else '?'
        model = getattr(rfdetr, cls)()
        res['resolution'] = model.model_config.resolution
        res['num_queries'] = model.model_config.num_queries
        res['patch_size'] = model.model_config.patch_size
        print('resolution', res['resolution'], flush=True)
        ds = f'{TMP}/pilot_s/rfdetr'; od = f'{TMP}/rf_{tag}'
        kw = dict(dataset_dir=ds, epochs=ep, batch_size=8, grad_accum_steps=1, num_workers=2, output_dir=od,
                  run_test=True, log_per_class_metrics=True, seed=42, device='cuda', tensorboard=False)
        res['train_kwargs'] = {k: v for k, v in kw.items() if k != 'dataset_dir'}
        t1 = time.time(); model.train(**kw); res['train_min'] = round((time.time() - t1) / 60, 2)
        best = f'{od}/checkpoint_best_total.pth'
        res['files'] = sorted(os.listdir(od))
        ev = model.evaluate(split='test', dataset_dir=ds, output_dir=od + '_eval', batch_size=8, num_workers=2, log_per_class_metrics=True, device='cuda')
        res['eval_in_memory_last_weights'] = {k: float(v) for k, v in ev.items()} if ev else None
        try:
            m2 = rfdetr.RFDETR.from_checkpoint(best, trust_checkpoint=True)
            ev2 = m2.evaluate(split='test', dataset_dir=ds, output_dir=od + '_eval2', batch_size=8, num_workers=2, log_per_class_metrics=True, device='cuda')
            res['eval_best_ckpt_test'] = {k: float(v) for k, v in ev2.items()} if ev2 else None
        except Exception as e:
            res['eval_best_error'] = repr(e)[:400]
        o = f'{OUT}/{tag}'; os.makedirs(o, exist_ok=True)
        for f in os.listdir(od):
            p = f'{od}/{f}'
            if os.path.isfile(p) and (f.endswith(('.csv', '.json', '.png', '.txt', '.log')) or f in ('checkpoint_best_total.pth',)): shutil.copy(p, o)
        res['status'] = 'ok'
    except Exception as e:
        import traceback; traceback.print_exc(); res['status'] = 'failed'; res['error'] = repr(e)[:600]
    json.dump(res, open(f'{OUT}/{tag}_result.json', 'w'), indent=1, default=str)
    print('RESULT', json.dumps(res, default=str)[:3000], flush=True)

if ROLE:
    worker(ROLE); sys.exit(0)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rfdetr[train,loggers]==1.12.1'], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
tar = next(os.path.join(r_, 'pilot_s.tar') for r_, d, f in os.walk('/kaggle/input') if 'pilot_s.tar' in f)
with tarfile.open(tar) as t: t.extractall(TMP)
ps = [subprocess.Popen([sys.executable, __file__], env=dict(os.environ, PS_ROLE=g, CUDA_VISIBLE_DEVICES=g)) for g in ('0', '1')]
for p in ps: p.wait()
json.dump({'total_min': round((time.time() - T0) / 60, 2)}, open(f'{OUT}/kernel_info.json', 'w'))
shutil.rmtree(f'{TMP}/pilot_s', ignore_errors=True)
