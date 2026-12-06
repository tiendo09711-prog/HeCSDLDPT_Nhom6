"""Local frozen image encoders. Pixels only: no filename, label or text encoder.

External extension authorized by the user on 2026-12-02. Model weights are pinned
and hash checked; inference never downloads files or calls a network service.
"""
from pathlib import Path
from functools import lru_cache
from time import perf_counter
import hashlib
import json
import os
import numpy as np
from PIL import Image
from features import prepare, CONFIG

BASE=Path(__file__).resolve().parent
VISUAL_DIMENSIONS={'dino_full':384,'dino_center':384,'siglip_full':768,'siglip_center':768}
MODEL_SPECS={
    'dino':dict(architecture='vit_small_patch14_reg4_dinov2',size=224,dimension=384,
        sha256='dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d'),
    'siglip':dict(architecture='vit_base_patch16_siglip_256',size=256,dimension=768,
        sha256='13ab9d238865f89b14005c5e92a099add04cbfab331a64245acab813509cb2b0')}


def unit_rows(array):
    a=np.asarray(array,dtype=np.float32)
    if not np.isfinite(a).all():raise ValueError('Đặc trưng thị giác chứa NaN/Inf.')
    norms=np.linalg.norm(a,axis=-1,keepdims=True)
    if np.any(norms<1e-8):raise ValueError('Đặc trưng thị giác có độ dài bằng0.')
    return (a/norms).astype('<f4')


@lru_cache(maxsize=2)
def encoder(name):
    import torch
    import timm
    from safetensors.torch import load_file
    from timm.models.vision_transformer import checkpoint_filter_fn
    spec=MODEL_SPECS[name];folder=BASE/'models'/name
    file=folder/'model.safetensors'
    if not file.is_file():raise ValueError('Thiếu trọng số local: '+str(file))
    if hashlib.sha256(file.read_bytes()).hexdigest()!=spec['sha256']:
        raise ValueError('Trọng số thị giác không khớp phiên đã khóa.')
    torch.set_num_threads(2)
    # Never pretrained=True: all runtime weights come from the checked local file.
    model=timm.create_model(spec['architecture'],pretrained=False,num_classes=0,img_size=spec['size'])
    state=checkpoint_filter_fn(load_file(str(file)),model)
    model.load_state_dict(state,strict=True)
    model.eval();cfg=json.loads((folder/'config.json').read_text(encoding='utf-8'))['pretrained_cfg']
    return model,np.array(cfg['mean'],dtype=np.float32),np.array(cfg['std'],dtype=np.float32)


def views(data,config=CONFIG):
    rgb,valid,metadata=prepare(data,config)
    ys,xs=np.where(valid);image=Image.fromarray(rgb).crop((int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)))
    w,h=image.size
    # Fixed, symmetric 75% view avoids dependence on the unreliable flower mask.
    center=image.crop((round(w*.125),round(h*.125),round(w*.875),round(h*.875)))
    return [image,center],rgb,valid,metadata


def encode_images(images,name,batch_size=8):
    import torch
    model,mean,std=encoder(name);size=MODEL_SPECS[name]['size'];output=[]
    with torch.inference_mode():
        for start in range(0,len(images),batch_size):
            tensors=[]
            for im in images[start:start+batch_size]:
                a=np.asarray(im.resize((size,size),Image.Resampling.BICUBIC),dtype=np.float32)/255.
                tensors.append(np.transpose((a-mean)/std,(2,0,1)))
            x=torch.from_numpy(np.stack(tensors));z=model(x)
            output.append(z.detach().cpu().numpy())
    return unit_rows(np.concatenate(output))


def extract_visual(data,config=CONFIG):
    started=perf_counter();ims,rgb,valid,metadata=views(data,config);vectors={};times={}
    for name in MODEL_SPECS:
        t=perf_counter();v=encode_images(ims,name)
        vectors[name+'_full'],vectors[name+'_center']=v
        times[name+'_ms']=1000*(perf_counter()-t)
    return dict(rgb=rgb,mask=valid,vectors=vectors,metadata=metadata,
        qa=dict(fallback=False,numeric_valid=True,semantic_status='full_frame_and_fixed_center_views_not_flower_segmentation',area_ratio=1.),
        shape_debug={},timings_ms=dict(times,extraction_total=1000*(perf_counter()-started)))
