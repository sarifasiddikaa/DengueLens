from pathlib import Path
import hashlib
import json
import threading
import time
import html
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from engine import read_image, assess, overlay, png_bytes

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="DengueLens | Environmental assessment", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.markdown('''<style>
.block-container{max-width:1440px;padding-top:2.4rem;padding-bottom:1.4rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 0% 0%,#EEE9FF,transparent 42%),radial-gradient(ellipse at 100% 0%,#FFEDE1,transparent 34%),#F8F9FD}
.dlhead{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:16px 22px;border-radius:19px;background:linear-gradient(110deg,#4323A5,#7142D3 54%,#A94092);color:#fff;box-shadow:0 8px 24px #4B278A20;margin-bottom:4px}
.dlbrand{display:flex;align-items:center;gap:12px}.dlbrand svg{width:42px;height:42px;flex:none}.dlname{font-size:25px;font-weight:800;letter-spacing:-.7px;line-height:1.05}.dlsub{font-size:12px;color:#F2E9FF;margin-top:5px}.dlheadnote{font-size:13px;color:#FFF0C9;font-weight:650;text-align:right}
.dlsection{font-weight:800;font-size:12px;letter-spacing:1.2px;color:#655184;margin:0 0 5px}.dltitle{font-size:19px;font-weight:780;color:#30254A;margin:0 0 6px;line-height:1.2}
.dlalert{border:1px solid #F2C1C5;border-left:5px solid #C72C3D;background:#FFF0F1;border-radius:15px;padding:15px 16px;color:#8F1D2B;margin-bottom:10px}.dlalert.review{border-color:#E8C98D;border-left-color:#B36C07;background:#FFF6E5;color:#754509}.dlalert.wait{border-color:#CFD9EE;border-left-color:#5674A6;background:#F0F4FC;color:#314A76}.dlalert svg{width:20px;height:20px;flex:none}.dlalertlabel{display:flex;align-items:center;gap:7px;font-size:10px;font-weight:800;letter-spacing:1.15px;text-transform:uppercase}.dlalert strong{display:block;font-size:23px;line-height:1.12;letter-spacing:-.5px;margin:8px 0}.dlalert p{font-size:13px;line-height:1.45;margin:0}
.dlrows{border:1px solid #E1DDEF;background:white;border-radius:14px;padding:2px 12px;margin-bottom:9px}.dlrow{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:9px 0;border-bottom:1px solid #EEEAF6;font-size:12px;color:#58536D}.dlrow:last-child{border-bottom:0}.dlrow b{font-size:12px;text-align:right;color:#344865}.dlrow b.found{color:#A32537}.dlrow b.review{color:#875207}
.dlmetrics{display:grid;grid-template-columns:1fr 1fr;gap:8px}.dlmetric{padding:10px 12px;border-radius:12px;background:#F0EBFF;border:1px solid #E4D9FA;color:#5234A0}.dlmetric:nth-child(2){background:#EAF3FF;border-color:#D6E7FA;color:#28578B}.dlmetric small{display:block;font-size:11px}.dlmetric strong{font-size:20px;line-height:1.3}
.dlfoot{border-top:1px solid #E2D9EF;margin-top:14px;padding-top:10px;font-size:12px;color:#625875}
[data-testid="stFileUploader"]{border-radius:13px;background:#F1EBFC;padding:8px;border:1px solid #DCD0F5}[data-testid="stFileUploaderDropzone"]{background:#fff;border:1px dashed #9876D6;border-radius:10px}
[data-testid="stBaseButton-primary"]{background:linear-gradient(105deg,#5630C8,#8742C7);border:0;color:white;border-radius:10px;font-weight:750;min-height:42px}[data-testid="stBaseButton-primary"]:hover{background:#5123B4;color:white}
[data-testid="stTabs"] [role="tab"]{font-weight:700;padding:6px 10px}
@media(max-width:700px){.dlhead{padding:13px 15px}.dlheadnote{display:none}.dlname{font-size:22px}.block-container{padding-top:2.2rem}.dlalert strong{font-size:21px}}
</style>''',unsafe_allow_html=True)
st.markdown('''<div class="dlhead"><div class="dlbrand"><svg viewBox="0 0 48 48" fill="none" aria-hidden="true"><rect x="1" y="1" width="46" height="46" rx="12" fill="#FFFFFF22" stroke="#FFE09A"/><path d="M10 18v-7h8M30 11h8v7M38 30v8h-8M18 38h-8v-8" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round"/><path d="M24 12c-2 5-10 12-10 18a10 10 0 0 0 20 0c0-6-8-13-10-18Z" fill="#FFE09A"/><circle cx="24" cy="29" r="4" fill="#5930BD"/></svg><div><div class="dlname">DengueLens</div><div class="dlsub">Environmental intelligence · AI-assisted source reduction</div></div></div><div class="dlheadnote">See the unseen. Act before dengue.</div></div>''',unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_models():
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(2)
    paths=[ROOT/'models/container_detection.pt',ROOT/'models/water_segmentation.pt']
    if not all(p.is_file() and p.stat().st_size>0 for p in paths):
        raise FileNotFoundError('Both trained checkpoint files must be in the models folder.')
    d,s=(YOLO(str(p)) for p in paths)
    if d.task!='detect' or s.task!='segment': raise ValueError('Unexpected checkpoint tasks.')
    if set(d.names.values())!={'Bottle','Coconut-Exocarp','Drain-Inlet','Tire','Vase'} or s.names.get(0)!='tire_with_water' or s.names.get(1)!='vase_with_water':
        raise ValueError('Checkpoint class mappings do not match the research dataset.')
    return d,s,threading.Lock()

def decision(res):
    # Distinguish raw water evidence from a matched container and the action rule.
    water = bool(res['mask'].any())
    matched = int(res['matched_masks'])
    action = bool(res['action'])
    if action:
        kind, title, message = 'action', 'Preventive action recommended', 'Visible water evidence matches a supported container. Verify in person, then empty, clean or cover it when safe.'
    elif matched:
        kind, title, message = 'review', 'Inspection required', 'Water evidence matched a container, but the uncertainty threshold was not met. Verify in person.'
    elif water:
        kind, title, message = 'review', 'Inspection required', 'Water-like evidence was detected but not matched to a supported container. Verify in person.'
    else:
        kind, title, message = 'review', 'Inspection required', 'No visible water mask was detected. Hidden water and missed detections remain possible; inspect in person.'
    return kind, title, message, water, matched


def preview(rgb, width=760, height=300):
    # Limit display size only; do not change inference or downloaded overlay.
    image = Image.fromarray(np.ascontiguousarray(rgb))
    image.thumbnail((width,height), Image.Resampling.LANCZOS)
    return image


def section(number,title):
    st.markdown(f'<div class="dlsection">{number}</div><div class="dltitle">{title}</div>',unsafe_allow_html=True)

scan,research,method=st.tabs(['Live assessment','Performance','Method'])
with scan:
    control, verdict, visual = st.columns([0.85,1.03,1.22],gap='medium')
    with control:
        section('01 / INPUT','Upload a photograph')
        uploaded=st.file_uploader('Choose a photograph',type=['jpg','jpeg','png','webp'],label_visibility='collapsed',help='Maximum 10 MB. Use a photograph you have permission to share.')
        # Local test data remains local; cloud samples must be approved separately.
        sample_dirs=[ROOT/'samples',ROOT.parent/'data/screened_eval/segmentation/test/images']
        sample_paths=sorted(p for folder in sample_dirs if folder.is_dir() for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})[:20]
        choice=None
        if sample_paths and uploaded is None:
            choice=st.selectbox('Or select a sample',[None]+sample_paths,format_func=lambda p:'Choose sample' if p is None else f'Sample {sample_paths.index(p)+1:02d}')
        raw=None; im=None
        try:
            raw=uploaded.getvalue() if uploaded is not None else choice.read_bytes() if choice is not None else None
            if raw is not None:
                if len(raw)>10*1024*1024: raise ValueError('File exceeds 10 MB.')
                im=read_image(raw)
        except Exception as e:
            st.error(f'Unable to read image: {e}')
        clicked=st.button('Analyze environment',type='primary',use_container_width=True,disabled=im is None)
        if im is not None: st.image(preview(im[:,:,::-1],340,130),caption='Input photograph')
        st.caption('Water segmentation supports tires and vases. Do not upload sensitive photographs.')
    key=hashlib.sha256(raw).hexdigest() if raw is not None and im is not None else None
    if clicked:
        st.session_state.pop('dl_result',None)
        try:
            with verdict:
                with st.spinner('Analyzing environmental evidence…'):
                    d,s,lock=load_models()
                    start=time.perf_counter()
                    with lock: result=assess(d,s,im)
                    st.session_state['dl_result']=(key,result,time.perf_counter()-start)
        except Exception as e:
            with verdict: st.error(f'Analysis could not be completed: {e}')
    saved=st.session_state.get('dl_result')
    ready=saved is not None and saved[0]==key and im is not None
    with verdict:
        section('02 / DECISION','Assessment result')
        if not ready:
            st.markdown('<div class="dlalert wait"><div class="dlalertlabel">AWAITING ANALYSIS</div><strong>Ready to scan</strong><p>Choose an image and run the assessment to see the recommended next step.</p></div>',unsafe_allow_html=True)
        else:
            _,res,elapsed=saved
            kind,title,msg,water,matched=decision(res)
            css='review' if kind=='review' else ''
            icon='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.3 3.9 2.5 18a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 4h.01"/></svg>'
            label='ACTION ALERT' if kind=='action' else 'REVIEW ALERT'
            st.markdown(f'<div class="dlalert {css}" role="status"><div class="dlalertlabel">{icon}{label}</div><strong>{title}</strong><p>{msg}</p></div>',unsafe_allow_html=True)
            water_text='Detected' if water else 'Not detected'
            match_text=f'{matched} matched' if matched else 'No match'
            container_text=f"{len(res['boxes'])} detected" if res['boxes'] else 'Not detected'
            st.markdown(f'<div class="dlrows"><div class="dlrow"><span>Supported containers</span><b>{container_text}</b></div><div class="dlrow"><span>Visible water evidence</span><b class="{"found" if water else ""}">{water_text}</b></div><div class="dlrow"><span>Container–water match</span><b>{match_text}</b></div></div>',unsafe_allow_html=True)
            st.markdown(f'<div class="dlmetrics"><div class="dlmetric"><small>Uncertainty index ↓</small><strong>{res["uncertainty"]:.2f}</strong></div><div class="dlmetric"><small>Inference time</small><strong>{elapsed:.2f}s</strong></div></div>',unsafe_allow_html=True)
    with visual:
        section('03 / EVIDENCE','Image analysis')
        if ready:
            mode=st.radio('Image view',['Combined','Containers','Water','Original'],horizontal=True,label_visibility='collapsed')
            rgb=overlay(im,res,mode in ('Combined','Containers'),mode in ('Combined','Water'))
            st.image(preview(rgb),caption='Violet: containers · cyan: water · amber: matched objects' if mode=='Combined' else mode)
        elif im is not None:
            st.image(preview(im[:,:,::-1]),caption='Awaiting analysis')
        else:
            st.info('Annotated image will appear here.')
    st.caption('Environmental image assessment only. Not a dengue diagnosis or safety certification. Verify findings in person; the uncertainty index is not a risk probability.')
    if ready:
        with st.expander('Technical details and exports',expanded=False):
            a,b=st.columns(2)
            a.metric('Water confidence score',f"{res['confidence']:.3f}")
            b.metric('Mask stability',f"{res['stability']:.3f}")
            st.caption('Stable empty masks can still be incorrect. Decision thresholds are illustrative, not field-validated.')
            if res['boxes']:
                st.dataframe(pd.DataFrame([{'Container':b['name'],'Detection score':round(b['confidence'],3),'Water match':'Matched' if b['water_match'] else 'Unmatched'} for b in res['boxes']]),hide_index=True,use_container_width=True)
            else: st.write('No supported containers detected.')
            report={k:v for k,v in res.items() if k!='mask'}
            report.update(recommendation=title,visible_water_detected=water,protocol='Illustrative thresholds; not clinically or operationally validated.',input_sha256=key,elapsed_seconds=round(elapsed,3))
            a,b=st.columns(2)
            a.download_button('Download combined annotated image',png_bytes(overlay(im,res,True,True)),'denguelens_analysis.png','image/png',use_container_width=True)
            b.download_button('Download analysis report',json.dumps(report,indent=2,ensure_ascii=False),'denguelens_report.json','application/json',use_container_width=True)

with research:
    st.subheader('Evidence, not just predictions')
    st.caption('Results from the completed pilot study. Detection: 176 screened test images. Segmentation: 15 test images.')
    a,b,c,d=st.columns(4)
    a.metric('Detection mAP@50','90.0%'); b.metric('Mask mAP@50','52.0%'); c.metric('Mean union-mask IoU','64.74%'); d.metric('Relative test AURC change','−4.50%')
    st.markdown('#### Model performance')
    st.dataframe(pd.DataFrame({'Metric':['Precision','Recall','mAP@50','mAP@50–95'],'Detection':[.885,.837,.900,.669],'Water masks':[.760,.423,.520,.324]}),column_config={'Detection':st.column_config.NumberColumn(format='percent'),'Water masks':st.column_config.NumberColumn(format='percent')},hide_index=True,use_container_width=True)
    a,b=st.columns(2,gap='large')
    with a:
        st.markdown('#### Detection by class')
        for name,val in [('Drain inlet',.983),('Coconut exocarp',.975),('Vase',.888),('Tire',.840),('Bottle',.812)]:
            st.write(f'{name} · **{val:.1%}**'); st.progress(val)
    with b:
        st.markdown('#### Uncertainty comparison')
        st.caption('AURC (lower is better) · screened validation and test')
        st.dataframe(pd.DataFrame({'Method':['Confidence','TTA only','Combined'],'Validation':[.235163,.599205,.241387],'Test':[.193613,.486303,.184894]}),hide_index=True,use_container_width=True)
        st.warning('The test improvement is small and statistically inconclusive. 95% bootstrap CI for AURC difference: −0.0360 to +0.0063. Confidence alone was better on validation.')
    graph=ROOT/'figures/final_test_risk_coverage.png'
    if graph.is_file(): st.image(str(graph),caption='Measured test risk–coverage curve · 15 test groups',use_container_width=True)
    st.markdown('#### Integrated demonstration')
    a,b,c=st.columns(3); a.metric('Images processed','26'); b.metric('Action suggested','10'); c.metric('Inspection required','16')
    st.caption('Demonstration counts, not decision accuracy. Eleven web-sourced examples are provisional qualitative examples, not independent ground truth.')

with method:
    st.subheader('How DengueLens works')
    cols=st.columns(4)
    for col,number,title,desc in zip(cols,['01','02','03','04'],['Detect','Segment','Assess','Recommend'],['YOLO11n locates five container classes.','YOLO11n-Seg highlights visible water in tires and vases.','Compare original, flipped, brighter and darker predictions.','Request human inspection when evidence is insufficient.']):
        with col:
            with st.container(border=True):
                st.caption(number); st.markdown(f'**{title}**'); st.write(desc)
    st.latex(r'U(x)=\frac{(1-C(x))+(1-S(x))}{2}')
    st.write('C is the area-weighted segmentation confidence. S is the mean intersection-over-union between the original mask and three transformed predictions. This is a heuristic, not a calibrated error probability.')
    st.write('The demonstration recommends verification and action only if a water mask matches its expected container class, at least 80% of its pixels lie inside that container box, and the image-level uncertainty index is at most 0.25. Otherwise it requests inspection. These thresholds were not validated as public health decision thresholds.')
    st.info('This tool does not detect dengue virus, diagnose dengue, confirm mosquito infestation or certify a location as safe. Hidden water, glare and missed detections remain important limitations.')
    with st.expander('Study limitations and reproducibility',expanded=True):
        st.write('Small water segmentation test set (15 images); limited negative and ambiguous labels; retrospective near-duplicate screening after model selection; non-deterministic MPS training operations; no field or entomological validation. The image-level union-mask IoU is different from instance mask AP. No causal impact on dengue incidence was evaluated.')
    st.markdown('**Research sources:** [VisText-Mosquito paper](https://arxiv.org/abs/2506.14629) · [Dataset v3](https://doi.org/10.17632/rtsfh7jh7p.3) · [WHO dengue guidance](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue) · [Selective classification](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)')

st.markdown('<div class="dlfoot">DengueLens · AI-assisted environmental assessment for proactive dengue prevention</div>',unsafe_allow_html=True)
