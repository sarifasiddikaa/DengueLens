"""CPU inference for the fixed DengueLens demonstration protocol."""
import io
import numpy as np
import cv2
from PIL import Image, ImageOps

MAX_PIXELS = 24_000_000

def read_image(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError('Image exceeds 24 megapixels. Please resize it first.')
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((1280,1280), Image.Resampling.LANCZOS)
        return np.array(im)[:,:,::-1].copy()

def iou(a,b):
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b)/u) if u else 1.0

def water(model, im):
    r = model.predict(im, imgsz=640, conf=0.25, retina_masks=True, device='cpu', verbose=False, save=False)[0]
    h,w = im.shape[:2]
    if r.masks is None or len(r.masks.data)==0:
        return np.zeros((h,w),bool), 0.0, [], []
    masks = r.masks.data.cpu().numpy()>0.5
    if masks.shape[1:] != (h,w):
        raise ValueError('Unexpected mask dimensions; verify Ultralytics version.')
    scores = r.boxes.conf.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    areas = masks.sum(axis=(1,2))
    confidence = float(np.average(scores, weights=areas)) if areas.sum() else 0.0
    return masks.any(axis=0), confidence, masks, classes

def assess(det,seg,im):
    r = det.predict(im,imgsz=512,conf=.25,device='cpu',verbose=False,save=False)[0]
    h,w = im.shape[:2]
    boxes=[]
    for b in r.boxes:
        x1,y1,x2,y2 = map(int,b.xyxy[0].tolist())
        x1,x2 = map(int,np.clip([x1,x2],0,w)); y1,y2 = map(int,np.clip([y1,y2],0,h))
        name=r.names[int(b.cls.item())]
        boxes.append(dict(name=name,confidence=float(b.conf.item()),xyxy=[x1,y1,x2,y2],water_match=False))
    base,conf,masks,classes=water(seg,im)
    flip,*_=water(seg,cv2.flip(im,1)); flip=np.fliplr(flip)
    bright,*_=water(seg,np.clip(im.astype(float)*1.15,0,255).astype(np.uint8))
    dark,*_=water(seg,np.clip(im.astype(float)*.85,0,255).astype(np.uint8))
    stability=float(np.mean([iou(base,flip),iou(base,bright),iou(base,dark)]))
    u=float(((1-conf)+(1-stability))/2)
    matched=0
    for m,c in zip(masks,classes):
        expected={0:'tire',1:'vase'}.get(int(c))
        if expected is None or not m.any(): continue
        found=False
        for b in boxes:
            if b['name'].lower()!=expected: continue
            x1,y1,x2,y2=b['xyxy']
            if m[y1:y2,x1:x2].sum()/m.sum()>=.8:
                b['water_match']=True; found=True
        matched+=int(found)
    action=bool(matched and u<=.25)
    return dict(boxes=boxes, mask=base, confidence=conf, stability=stability, uncertainty=u, matched_masks=matched, action=action)

def overlay(im, result, show_boxes=True, show_water=True):
    out=im.copy()
    mask=result['mask']
    if show_water and mask.any():
        # BGR teal/cyan for water evidence
        out[mask]=(out[mask].astype(float)*.48+np.array([205,213,24])*.52).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,(225,235,30),max(1,round(max(im.shape[:2])/500)))
    if show_boxes:
        scale=max(.45,max(im.shape[:2])/1100*.65)
        thick=max(1,round(scale*2))
        for b in result['boxes']:
            x1,y1,x2,y2=b['xyxy']; color=(48,177,249) if b['water_match'] else (213,105,111)
            cv2.rectangle(out,(x1,y1),(max(x1,x2-1),max(y1,y2-1)),color,thick)
            text=f"{b['name']} {b['confidence']:.0%}"
            (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,thick)
            top=max(0,y1-th-bl-8); right=min(out.shape[1],x1+tw+10)
            cv2.rectangle(out,(x1,top),(right,min(out.shape[0]-1,top+th+bl+8)),color,-1)
            cv2.putText(out,text,(x1+4,top+th+3),cv2.FONT_HERSHEY_SIMPLEX,scale,((16,31,35) if b['water_match'] else (255,255,255)),thick,cv2.LINE_AA)
    return cv2.cvtColor(out,cv2.COLOR_BGR2RGB)

def png_bytes(rgb):
    buf=io.BytesIO(); Image.fromarray(rgb).save(buf,format='PNG'); return buf.getvalue()
