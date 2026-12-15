#!/usr/bin/env python3
"""Export recorded research curves and inference-only Cityscapes outputs. No training."""
import argparse, csv, gc, json, math, os, sys, traceback
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

PROJECT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('OUTPUT_ROOT', str(PROJECT/'outputs'))).expanduser().resolve()
ROOT=Path(os.environ.get('CITYSCAPES_ROOT', str(PROJECT/'cityscapes'))).expanduser().resolve()
DEST=Path(os.environ.get('EVI_PAPER_DEST', str(OUT/'paper_export'))).expanduser().resolve()
SNAPSHOT=PROJECT/'publication/ablation_snapshots/20261215T071933Z'
SPECS={
'F10':('F10_full_evigeo_v2_1_stabilized_dinov2_base_1_16_s2026','f10_full_evigeo_v2_1_stabilized_base_1_16.yaml'),
'A1':('A1_full_no_dpr_v2_1_s2026','a1_full_no_dpr_v2_1_s2026.yaml'),
'A2':('A2_full_no_mab_loss_v2_1_s2026','a2_full_no_mab_loss_v2_1_s2026.yaml'),
'A3':('A3_full_no_sgmix_v2_1_s2026','a3_full_no_sgmix_v2_1_s2026.yaml'),
'A4':('A4_full_no_featdistill_v2_1_s2026','a4_full_no_featdistill_v2_1_s2026.yaml'),
'A5':('A5_full_no_sgmix_no_featdistill_v2_1_s2026','a5_full_no_sgmix_no_featdistill_v2_1_s2026.yaml')}
NAMES=['road','sidewalk','building','wall','fence','pole','traffic light','traffic sign','vegetation','terrain','sky','person','rider','car','truck','bus','train','motorcycle','bicycle']
PALETTE=np.array([(128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),(250,170,30),(220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),(255,0,0),(0,0,142),(0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32)],np.uint8)
LABEL_IDS=[7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33]
COLORS={'F10':'#4477AA','A1':'#66CCEE','A2':'#228833','A3':'#CCBB44','A4':'#AA3377','A5':'#EE6677','Baseline':'#555555'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':130,'savefig.dpi':300})

def display_name(key):
    return "A4 (Ours)" if key == "A4" else key

def savefig(fig, name, dest=None):
    fig.suptitle(
        "ProtoSMet-SSL | A4 (Ours)",
        fontsize=11,
        fontweight="medium"
    )
    dest=dest or DEST/'figures'; dest.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(dest/f'{name}.{ext}',bbox_inches='tight',dpi=300)
    plt.close(fig)

def writecsv(path, records):
    if not records: return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)

def readrows(p):
    rows={}
    with p.open(newline='') as f:
        for r in csv.DictReader(f):
            try:
                e=int(r['epoch']); assert math.isfinite(float(r['ema_miou'])); rows[e]=r
            except (ValueError,TypeError,KeyError,AssertionError): continue
    if set(rows)!=set(range(180)): raise ValueError(f'Incomplete epoch history: {p}')
    return [rows[e] for e in sorted(rows)]

def recorded():
    curves={}
    for k,(f,c) in SPECS.items():
        metrics=OUT/f/'metrics_epoch.csv'
        if not metrics.is_file(): metrics=SNAPSHOT/k/'metrics_epoch.csv'
        curves[k]=readrows(metrics)
    summary=[]
    for k,rs in curves.items():
        b=max(rs,key=lambda r:float(r['ema_miou'])); l=rs[-1]
        summary.append(dict(model=k,best_ema=float(b['ema_miou']),best_epoch=int(b['epoch'])+1,
            best_student=max(float(r['student_miou']) for r in rs),final_ema=float(l['ema_miou']),
            boundary_at_best=float(b['ema_boundary_iou']),small_at_best=float(b['ema_small_obj_miou']),
            ece_at_best=float(b['ema_ece']),peak_vram=float(l['peak_vram_gb']),hours=float(l['cumulative_gpu_hours']),
            max_pre_grad=max(float(r['grad_norm_pre_max']) for r in rs),max_post_grad=max(float(r['grad_norm_post_max']) for r in rs)))
    writecsv(DEST/'tables'/'recorded_full_results.csv',summary)
    for key,title,scale in [('ema_miou','EMA mIoU (%)','linear'),('student_miou','Student mIoU (%)','linear'),('loss_total','Recorded training loss','log'),('mask_accept_ratio','Pseudo-label acceptance ratio','linear'),('ema_boundary_iou','Boundary IoU (%)','linear'),('ema_small_obj_miou','Small-object mIoU (%)','linear'),('ema_ece','ECE (%)','linear'),('grad_norm_pre_median','Median gradient norm before clipping','log'),('grad_norm_post_median','Median gradient norm after clipping','log'),('grad_norm_pre_max','Maximum gradient norm before clipping','log'),('grad_norm_post_max','Maximum gradient norm after clipping','log')]:
        fig,ax=plt.subplots(figsize=(7.4,4.2))
        for k,rs in curves.items():
            ax.plot([int(r['epoch'])+1 for r in rs],[float(r[key]) for r in rs],label=display_name(k),color=COLORS[k],lw=2 if k=='A4' else 1.1,alpha=.95)
        if key=='ema_miou': ax.axhline(83.6,color='0.35',ls='--',lw=1,label='Paper reference (83.60)')
        ax.set(xlabel='Epoch (1-based)',ylabel=title,yscale=scale); ax.grid(alpha=.18); ax.legend(ncol=3,fontsize=8,frameon=False)
        if key=='loss_total': ax.set_title('Objectives differ across ablations; not a common loss scale',fontsize=9)
        savefig(fig,'recorded_'+key)
    for key,label in [('best_ema','Best EMA mIoU (%)'),('final_ema','Final EMA mIoU (%)'),('boundary_at_best','Boundary IoU (%) at best EMA'),('small_at_best','Small-object mIoU (%) at best EMA'),('ece_at_best','ECE (%) at best EMA'),('peak_vram','Recorded peak training VRAM (GB, log units)'),('hours','Recorded training + validation hours')]:
        fig,ax=plt.subplots(figsize=(7.2,3.9)); names=[r['model'] for r in summary]; vals=[r[key] for r in summary]
        if key in ('best_ema','final_ema','boundary_at_best','small_at_best'):
            ax.scatter([display_name(k) for k in names],vals,c=[COLORS[k] for k in names],s=65,zorder=3)
            ax.set_ylim(min(vals)-.23,max(vals)+.32)
            if key=='best_ema': ax.axhline(83.6,ls='--',color='0.4',label='Paper reference'); ax.set_ylim(83.45,max(vals)+.32); ax.legend(frameon=False)
        else:
            ax.bar([display_name(k) for k in names],vals,color=[COLORS[k] for k in names]); ax.set_ylim(0,max(vals)*1.2)
        for i,v in enumerate(vals): ax.annotate(f'{v:.3f}' if key!='hours' else f'{v:.2f}',(i,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
        ax.set_ylabel(label); ax.grid(axis='y',alpha=.2); savefig(fig,'comparison_'+key)
    ref=summary[0]['best_ema']; fig,ax=plt.subplots(figsize=(7,3.8)); labels=[display_name(r['model']) for r in summary[1:]]; ds=[r['best_ema']-ref for r in summary[1:]]
    ax.barh(labels,ds,color=['#228833' if d>=0 else '#AA3377' for d in ds]); ax.axvline(0,color='0.4'); ax.set_xlabel('Best EMA mIoU difference vs F10 (percentage points)'); ax.grid(axis='x',alpha=.2); ax.set_xlim(-.30,.22)
    for i,d in enumerate(ds): ax.text(d+(.008 if d>=0 else -.008),i,f'{d:+.3f}',va='center',ha='left' if d>=0 else 'right')
    savefig(fig,'ablation_delta'); print('Recorded plots complete',flush=True)

def data_paths():
    paths=sorted((ROOT/'leftImg8bit'/'val').glob('*/*_leftImg8bit.png'))
    if len(paths)!=500: raise RuntimeError(f'Expected 500 official validation RGB images, found {len(paths)}')
    return paths

def gt_for(p):
    name=p.name.replace('_leftImg8bit.png',''); folder=ROOT/'gtFine'/'val'/p.parent.name
    train=folder/(name+'_gtFine_labelTrainIds.png'); raw=folder/(name+'_gtFine_labelIds.png')
    if train.exists(): a=np.asarray(Image.open(train),dtype=np.uint8).copy(); a[a>=19]=255; return a
    a=np.asarray(Image.open(raw)); lut=np.full(256,255,np.uint8); lut[LABEL_IDS]=np.arange(19,dtype=np.uint8); return lut[a.astype(np.uint8)]

def rgbmask(a):
    lut=np.zeros((256,3),np.uint8); lut[:19]=PALETTE; return lut[a.astype(np.uint8)]

def checkpoint_state(torch,ckpt,model,official=False):
    try: obj=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True)
    except (RuntimeError,TypeError): obj=torch.load(ckpt,map_location='cpu',weights_only=False)
    want=model.state_dict()
    def state(x):
        if not isinstance(x,dict) or not x: return None
        if not all(torch.is_tensor(v) for v in x.values()): return None
        for prefix in ('module.','_orig_mod.'):
            if all(k.startswith(prefix) for k in x): x={k[len(prefix):]:v for k,v in x.items()}
        if set(x)!=set(want): return None
        if any(x[k].shape!=want[k].shape for k in want): return None
        return x
    def walk(x,path=(),depth=0):
        if depth>3 or not isinstance(x,dict): return
        s=state(x)
        if s is not None: yield (path,s); return
        for k,v in x.items():
            if isinstance(v,dict) and not any(w in str(k).lower() for w in ('optim','rng','scheduler','research_state')): yield from walk(v,path+(str(k),),depth+1)
    candidates=list(walk(obj)); ema=[(p,s) for p,s in candidates if any('ema' in k.lower() or 'teacher' in k.lower() for k in p)]
    # A bare, strictly matching state_dict is also accepted for the compact EMA export.
    bare=[(p,s) for p,s in candidates if not p]
    chosen=ema if ema else (bare if bare else (candidates if official else []))
    if len(chosen)!=1: raise RuntimeError(f'Cannot unambiguously identify EMA state in {ckpt}. Matching candidates: {[p for p,s in candidates]}; top keys: {list(obj)[:30]}')
    path,s=chosen[0]; model.load_state_dict(s,strict=True); print('Loaded strictly:',ckpt,'state key:',path,flush=True)
    del obj,candidates,chosen,s; gc.collect(); return '/'.join(path) or '<root>'

def inference_one(k,paths,selected):
    import torch
    from evigeo.config_schema import load_experiment_config
    from evigeo.models.evigeo_dpt import build_segmentor_from_config
    if k=='Baseline':
        cfgp=PROJECT/'configs/experiments/p00_official_eval_base_1_16.yaml'
        ckpt=Path(os.environ.get('EVI_BASELINE_CHECKPOINT', str(Path(os.environ.get('HF_CKPT_DIR', str(PROJECT/'official_checkpoints')))/'cityscapes_unimatch_v2_1_16labels_dinov2_base.pth')))
    else:
        f,c=SPECS[k]; cfgp=PROJECT/'configs/experiments'/c
        ckpt=Path(os.environ.get(f'EVI_{k}_CHECKPOINT', str(OUT/f/'best_ema.pth')))
    cfg=load_experiment_config(cfgp); model=build_segmentor_from_config(cfg,load_pretrained_backbone=False)
    statekey=checkpoint_state(torch,ckpt,model,k=='Baseline'); model=model.cuda().eval()
    tile=int(cfg['crop_size']); assert tile%14==0
    stride=tile*2//3; mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    dest=DEST/'predictions'/k; dest.mkdir(parents=True,exist_ok=True); cm=np.zeros((19,19),np.int64); counts=np.zeros(15,np.int64); sum_conf=np.zeros(15); sum_correct=np.zeros(15); records=[]
    def starts(n): return list(dict.fromkeys(list(range(0,n-tile+1,stride))+[n-tile]))
    with torch.inference_mode():
        for i,p in enumerate(paths):
            arr=np.asarray(Image.open(p).convert('RGB')).copy(); gt=gt_for(p); h,w=gt.shape
            assert arr.shape[:2]==(h,w) and min(h,w)>=tile
            x=(torch.from_numpy(arr).permute(2,0,1)[None].cuda().float()/255-mu)/sd
            scores=torch.zeros((19,h,w),device='cuda',dtype=torch.float32); n=torch.zeros((h,w),device='cuda',dtype=torch.float32)
            for y in starts(h):
                for z in starts(w):
                    with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x[:,:,y:y+tile,z:z+tile])
                    if not torch.is_tensor(logits) or logits.shape!=(1,19,tile,tile): raise RuntimeError(f'Unexpected model output: {type(logits)} {getattr(logits,"shape",None)}')
                    scores[:,y:y+tile,z:z+tile]+=logits[0].float().softmax(0); n[y:y+tile,z:z+tile]+=1
            conf,pred=(scores/n).max(0); pred=pred.cpu().numpy().astype(np.uint8); conf=conf.cpu().numpy(); valid=gt<19
            if not np.isfinite(conf).all(): raise RuntimeError(f'Nonfinite confidence: {p}')
            local=np.bincount(19*gt[valid].astype(np.int64)+pred[valid],minlength=361).reshape(19,19); cm+=local
            b=np.minimum((conf[valid]*15).astype(np.int64),14); counts+=np.bincount(b,minlength=15); sum_conf+=np.bincount(b,weights=conf[valid],minlength=15); sum_correct+=np.bincount(b,weights=(pred[valid]==gt[valid]),minlength=15)
            name=p.stem.replace('_leftImg8bit',''); Image.fromarray(pred).save(dest/(name+'_trainId.png'))
            diag=np.diag(local); union=local.sum(0)+local.sum(1)-diag; iou=np.divide(diag,union,out=np.full(19,np.nan),where=union>0)
            records.append(dict(image=name,pixel_accuracy=float(diag.sum()/max(1,local.sum())),image_mean_iou=float(np.nanmean(iou))*100))
            if i in selected:
                sdpath=DEST/'qualitative'/name; sdpath.mkdir(parents=True,exist_ok=True)
                if not (sdpath/'RGB.png').exists(): Image.fromarray(arr).save(sdpath/'RGB.png'); Image.fromarray(rgbmask(gt)).save(sdpath/'GT.png'); Image.fromarray(gt).save(sdpath/'GT_trainId.png')
                mask=rgbmask(pred); Image.fromarray(mask).save(sdpath/(k+'_mask.png'))
                overlay=(.55*arr+.45*mask).astype(np.uint8); Image.fromarray(overlay).save(sdpath/(k+'_overlay.png'))
                err=arr.copy(); err[valid&(pred!=gt)]=[240,30,45]; err[~valid]=[80,80,80]; Image.fromarray(err).save(sdpath/(k+'_errors.png'))
                Image.fromarray(np.round(conf*255).astype(np.uint8)).save(sdpath/(k+'_confidence_u8.png'))
            if (i+1)%25==0 or i==0: print(f'{k}: {i+1}/{len(paths)}',flush=True)
    diag=np.diag(cm); union=cm.sum(0)+cm.sum(1)-diag; iou=np.divide(diag,union,out=np.full(19,np.nan),where=union>0)*100
    np.save(dest/'confusion.npy',cm); writecsv(dest/'per_image.csv',records); writecsv(dest/'per_class.csv',[dict(class_name=n,iou_percent=float(v),gt_pixels=int(g)) for n,v,g in zip(NAMES,iou,cm.sum(1))]);
    calib=[dict(bin=i,count=int(c),mean_confidence=float(sum_conf[i]/c) if c else None,accuracy=float(sum_correct[i]/c) if c else None) for i,c in enumerate(counts)]
    writecsv(dest/'calibration.csv',calib); ece=100*np.abs(sum_conf-sum_correct).sum()/counts.sum()
    result=dict(model=k,images=len(paths),miou=float(np.nanmean(iou)),pixel_accuracy=float(diag.sum()/cm.sum())*100,ece=float(ece),checkpoint=str(ckpt),checkpoint_state_key=statekey,crop=tile,stride=stride,protocol='Native RGB resolution; ImageNet normalization; BF16 tile inference; FP32 overlapping softmax average; GT train IDs; independent visualization protocol (not necessarily identical to training evaluator).')
    (dest/'inference_summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

def render():
    base=DEST/'predictions'; completed=[k for k in ['Baseline','F10','A4','A1','A2','A3','A5'] if (base/k/'inference_summary.json').exists()]
    if not completed: return
    metrics=[]; cls=[]
    for k in completed:
        metrics.append(json.loads((base/k/'inference_summary.json').read_text()))
        with (base/k/'per_class.csv').open() as f: vals=[float(r['iou_percent']) for r in csv.DictReader(f)]
        cls.append(vals); cm=np.load(base/k/'confusion.npy'); norm=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)>0)
        fig,ax=plt.subplots(figsize=(8.2,7.5)); im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(19),NAMES,rotation=65,ha='right'); ax.set_yticks(range(19),NAMES); ax.set(xlabel='Predicted class',ylabel='Ground-truth class',title=display_name(k)+' — row-normalized confusion matrix'); fig.colorbar(im,ax=ax,shrink=.75); savefig(fig,'inference_confusion_'+k)
    writecsv(DEST/'tables'/'inference_only_summary.csv',metrics); writecsv(DEST/'tables'/'inference_per_class.csv',[{'class_name':n,**{k:float(cls[j][i]) for j,k in enumerate(completed)}} for i,n in enumerate(NAMES)])
    fig,ax=plt.subplots(figsize=(12,6)); im=ax.imshow(np.asarray(cls),vmin=0,vmax=100,cmap='viridis',aspect='auto'); ax.set_xticks(range(19),NAMES,rotation=55,ha='right'); ax.set_yticks(range(len(completed)),[display_name(k) for k in completed])
    for j,vs in enumerate(cls):
        for i,v in enumerate(vs): ax.text(i,j,f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if v<65 else 'black')
    fig.colorbar(im,ax=ax,label='IoU (%)'); savefig(fig,'inference_class_iou_heatmap')
    if 'Baseline' in completed and 'A4' in completed:
        delta=np.asarray(cls[completed.index('A4')])-np.asarray(cls[completed.index('Baseline')]); fig,ax=plt.subplots(figsize=(8,6)); ax.barh(NAMES,delta,color=np.where(delta>=0,'#228833','#AA3377')); ax.axvline(0,color='0.4'); ax.set_xlabel('ProtoSMet-SSL minus official checkpoint IoU (pp; independent protocol)'); savefig(fig,'inference_a4_vs_baseline_class_delta')
    fig,ax=plt.subplots(figsize=(5,4.5)); ax.plot([0,1],[0,1],ls='--',color='0.5')
    for k in completed:
        with (base/k/'calibration.csv').open() as f: rr=[r for r in csv.DictReader(f) if int(r['count'])>0]
        ax.plot([float(r['mean_confidence']) for r in rr],[float(r['accuracy']) for r in rr],marker='.',label=display_name(k),color=COLORS[k])
    ax.set(xlabel='Mean confidence',ylabel='Pixel accuracy',xlim=(0,1),ylim=(0,1)); ax.legend(frameon=False,fontsize=8); savefig(fig,'inference_reliability')
    for d in sorted((DEST/'qualitative').glob('*')):
        if not d.is_dir(): continue
        names=['RGB','GT']+[k+'_mask' for k in completed if (d/(k+'_mask.png')).exists()]; cols=3; nr=math.ceil(len(names)/cols)
        fig,axs=plt.subplots(nr,cols,figsize=(12,nr*2.4),squeeze=False)
        for ax in axs.flat: ax.axis('off')
        for ax,n in zip(axs.flat,names): ax.imshow(Image.open(d/(n+'.png'))); ax.set_title(display_name(n.replace('_mask','')),fontsize=10)
        fig.tight_layout(pad=.5); dest=DEST/'qualitative_panels'; dest.mkdir(exist_ok=True); fig.savefig(dest/(d.name+'.png'),dpi=200,bbox_inches='tight'); plt.close(fig)
    from matplotlib.patches import Patch
    fig,ax=plt.subplots(figsize=(10,2)); ax.axis('off'); ax.legend(handles=[Patch(color=c/255,label=n) for n,c in zip(NAMES,PALETTE)],loc='center',ncol=5,frameon=False,fontsize=9); savefig(fig,'cityscapes_legend')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['plots','infer','render']); ap.add_argument('--models',nargs='+',choices=['Baseline',*SPECS],default=['A4','Baseline','F10','A1','A2','A3','A5']); a=ap.parse_args(); DEST.mkdir(parents=True,exist_ok=True)
    if a.mode=='plots': recorded(); return
    if a.mode=='render': render(); return
    paths=data_paths(); selected=set(np.linspace(0,len(paths)-1,24,dtype=int)); writecsv(DEST/'qualitative_selection.csv',[dict(index=i,image=paths[i].name) for i in sorted(selected)])
    for k in a.models:
        if (DEST/'predictions'/k/'inference_summary.json').exists(): print('Skipping completed',k,flush=True); continue
        try: inference_one(k,paths,selected)
        except Exception:
            traceback.print_exc(); (DEST/f'ERROR_{k}.txt').write_text(traceback.format_exc()); gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception: pass
        # Save an early paper panel after the three priority models.
        if k=='F10':
            try: render()
            except Exception: traceback.print_exc()
    render(); missing=[k for k in a.models if not (DEST/'predictions'/k/'inference_summary.json').exists()]; print('Missing models:',missing,flush=True); sys.exit(bool(missing))
if __name__=='__main__': main()
