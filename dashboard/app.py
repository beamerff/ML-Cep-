from pathlib import Path
import json, sys, subprocess, time, uuid
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from src import train
from experiments import compare, configure, config_for

BASE = Path(__file__).resolve().parent
REF = BASE.parent/'Group01_ECG_IEEE'/'Group01_ECG'/'results'
RUNS = BASE/'runs'
RUNS.mkdir(exist_ok=True)
st.set_page_config(page_title='Pulse | ECG lab', layout='wide')
st.html("""<style>.stMainBlockContainer{max-width:1380px;padding-top:3rem}
[data-testid=stMetric]{background:#102331;border:1px solid #214051;padding:16px;border-radius:14px}
[data-testid=stMetricValue]{color:#60e1cd}
</style>""")
state = st.session_state
pages = ['Overview','Dataset explorer','Preprocessing','Live training','Experiment comparison','Model comparison','ECG simulator','Explainability','Results']
st.sidebar.title('∿ Pulse')
st.sidebar.caption('GROUP 01   /   ECG LAB')
page = st.sidebar.radio('Workspace',pages,label_visibility='collapsed')
from source_manager import manage_sources
sources,source=manage_sources(RUNS,REF)
folder = sources[source]
config=config_for(folder)
penalty=config['penalty']
st.sidebar.caption(f"Seed {config['seed']} · {config['trees']} trees · Depth ≤ {config['depth']} · {config['history']} beats · {penalty}× penalty")
st.sidebar.caption('MIT-BIH Arrhythmia Database · Educational use only')
st.caption('VENTRICULAR BEAT DETECTION   /   '+source.upper())
st.title(page)

@st.cache_data
def read(path):
    return pd.read_csv(path)

@st.cache_data(max_entries=3)
def signal(rec):
    r=train.wfdb.read_record(str(BASE/'data'/str(rec)),layout='uniform').to_legacy_record()
    return r.p_signal[:,r.sig_name.index('MLII')]

def plot(fig,height=340):
    fig.update_layout(height=height,margin=dict(l=10,r=15,t=24,b=12),colorway=['#51e5cf','#88aaff','#ff859c','#f6ce76','#ad8fff','#62bcff','#fc967b'])
    st.plotly_chart(fig,width='stretch',config={'displaylogo':False})

def cards(**items):
    for col,(key,val) in zip(st.columns(len(items)),items.items()):
        col.metric(key.replace('_',' '),val)

def choose():
    return st.selectbox('Classifier',models,index=models.index('Joint'))

folds=read(folder/'folds.csv')
models=sorted(folds.model.unique())
metrics=['P','R','F1','AP','cost']
names={'P':'Precision','R':'Recall','AP':'Average precision','cost':'Cost / 1,000'}
summary=folds.groupby('model')[metrics].mean().sort_values('cost').reset_index()
if page=='Overview':
    beats=read(folder/'beats.csv.gz')
    st.markdown('**Can a model recognize ventricular beats in an unseen patient?** Explore five patient-separated test folds across seven classifiers.')
    cards(Records=beats.record.nunique(),Patients=beats.group.nunique(),Test_beats=f'{len(beats):,}',Ventricular=f'{beats.truth.mean():.2%}')
    st.subheader('Model performance')
    metric=st.radio('Mean across folds',metrics,index=2,horizontal=True,format_func=lambda k:names.get(k,k))
    order=summary.sort_values(metric,ascending=metric=='cost')
    plot(px.bar(order,x='model',y=metric,text_auto='.3f',labels=names|{'model':''},color_discrete_sequence=['#51e5cf']))
    st.caption(f'Each missed ventricular beat costs {penalty} false alarms. Lower cost is better.')
    st.info('Start a run in Live training. Select the completed run in the sidebar to explore its predictions throughout the lab.')
elif page=='Experiment comparison':
    compare(sources,source,plot)
elif page=='Live training':
    st.write('Five patient-separated folds · 7 models · 2 configurations per search · 100 validation thresholds')
    st.caption('Each fold includes 7 primary searches and 16 forest control searches. The chart shows primary test scores only.')
    process=state.get('worker')
    active=process is not None and process.poll() is None
    experiment=configure(active)
    left,right=st.columns(2)
    if left.button('Start training',type='primary',disabled=active or not experiment['name']):
        state.log=RUNS/(uuid.uuid4().hex+'.log')
        state.running_config=experiment.copy()
        state.started=time.time()
        state.stopped=False
        with state.log.open('wb') as out:
            state.worker=subprocess.Popen([sys.executable,'-u','src/train.py',json.dumps(experiment)],cwd=BASE,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        st.rerun()
    if right.button('Stop training',disabled=not active):
        process.terminate()
        process.wait()
        state.stopped=True
        st.rerun()
    if process is None:
        st.info('Ready to train on 44 recordings. Your original study remains available during training.')
        st.stop()

    if 'running_config' in state:
        st.text('Training log · '+state.running_config['name'])
    @st.fragment(run_every=1 if active else None)
    def monitor():
        code=process.poll()
        if active and code is not None:
            st.rerun()
        lines=state.log.read_text(errors='replace').splitlines()
        searches=[line for line in lines if line.startswith('Fold ')]
        seconds=int((time.time() if active else state.log.stat().st_mtime)-state.started)
        if active:
            st.write(lines[-1] if len(lines)>1 else 'Checking dataset integrity…')
        elif state.stopped:
            st.warning('Stopped. Partial results are excluded from the source selector.')
        elif code:
            st.error('Training failed. See the log below.')
        else:
            st.success('Training complete. Open Experiment comparison to compare with Original CEP.')
        finished=115 if code==0 else max(0,len(searches)-1)
        st.progress(finished/115,text=f'{finished} / 115 searches complete  ·  {seconds} s elapsed')
        if lines:
            path=Path(lines[0])/'progress.csv'
            if path.parent.parent==RUNS and path.is_file():
                rows=[s.split(',') for s in path.read_text().splitlines() if s.count(',')==len(folds.columns)-1]
                if rows:
                    df=pd.DataFrame(rows,columns=folds.columns)
                    df=df.astype({k:float for k in metrics})
                    df.fold=df.fold.astype(int)+1
                    row=df.iloc[-1]
                    cards(Latest=row.model,Precision=f'{row.P:.2%}',Recall=f'{row.R:.2%}',F1=f'{row.F1:.2%}')
                    plot(px.line(df,x='fold',y='F1',color='model',markers=True,range_y=[0,1]).update_xaxes(dtick=1,range=[.9,5.1]))
                    st.dataframe(df.groupby('model')[metrics].mean().rename(columns=names))
        with st.expander('Activity log'):
            st.code('\n'.join(lines[-30:]))
    monitor()
elif page in ['Dataset explorer','Preprocessing','ECG simulator']:
    beats=read(folder/'beats.csv.gz')
    records=sorted(beats.record.unique())
    rec=st.selectbox('ECG record',records,index=records.index(200))
    d=beats[beats.record==rec].sort_values('sample')
    x=signal(rec)
    if page=='ECG simulator':
        model=choose()
        if model!='Joint':
            scores=read(folder/'scores.csv.gz')
            d=scores[(scores.model==model)&(scores.record==rec)].sort_values('sample')
        threshold=folds[(folds.model==model)&(folds.fold==d.fold.iloc[0])].threshold.iloc[0]
        st.caption(f'Held-out predictions · Fold {d.fold.iloc[0]+1} · Threshold {threshold:.2f} · {d.flag.sum():,} flags')
        html=(BASE/'monitor.html').read_text(encoding='utf8')
        # The canvas slices a sample array, so omit the pandas index.
        waveform=pd.Series(x).to_json(orient='values',double_precision=5)
        predictions=d[['sample','flag','truth','score']].to_json(orient='values')
        st.iframe(html.replace('DATA_X',waveform).replace('DATA_B',predictions),height=430)
        st.markdown(':green[● Other]  ·  :red[● Ventricular flag]  ·  :orange[! Prediction differs from reference]')
        st.caption('Eight-second scrolling window. Playback uses recorded test scores at annotated beat locations. Scores are model outputs, not clinical probabilities.')
    elif page=='Dataset explorer':
        cards(Eligible_beats=len(d),Ventricular=int(d.truth.sum()),Duration=f'{len(x)/360/60:.1f} min')
        start=st.slider('Jump to (seconds)',0,len(x)//360-10,20)
        st.caption('Drag the waveform left or right to pan. The slider jumps to a new ten-second window.')
        # Keep the entire lead available when Plotly moves the viewport.
        fig=go.Figure(go.Scattergl(x0=0,dx=1/360,y=x.astype('float32'),name='MLII',
                                   mode='lines',line=dict(width=1.6)))
        fig.add_scatter(x=d['sample']/360,y=x[d['sample']],mode='markers+text',
                        text=d.symbol,textposition='top center',name='Reference')
        fig.update_xaxes(title='Seconds',range=[start,start+10],minallowed=0,maxallowed=len(x)/360)
        fig.update_yaxes(title='mV',fixedrange=True)
        plot(fig.update_layout(dragmode='pan',legend=dict(orientation='h',y=1.05)),410)
        st.subheader('Heartbeat symbols in this record')
        st.caption('Counts cover all eligible beats in the recording. The letters are case-sensitive [MIT-BIH annotations](https://physionet.org/static/lightwave/doc/annotations.html), not model predictions.')
        meanings={
            'N':'Normal beat',
            'V':'Premature ventricular contraction — an early beat from a lower chamber',
            'A':'Atrial premature beat — an early beat from an upper chamber',
            'F':'Fusion beat — normal and ventricular impulses combine in one beat',
            'a':'Early atrial beat with altered conduction through the ventricles',
            'L':'Left bundle branch block — delayed activation of the left ventricle',
            'R':'Right bundle branch block — delayed activation of the right ventricle',
            'J':'Early beat from the junction between the atria and ventricles',
            'S':'Early or ectopic beat from above the ventricles',
            'e':'Atrial escape beat — a backup beat from an upper chamber',
            'j':'Junctional escape beat — a backup beat from the atrioventricular junction',
            'E':'Ventricular escape beat — a backup beat from a lower chamber',
            'Q':'Unclassifiable beat — the beat type could not be determined',
        }
        counts=d.symbol.value_counts().rename_axis('Symbol').reset_index(name='Count')
        counts['Meaning']=counts.Symbol.map(meanings).fillna('See the MIT-BIH annotation guide')
        st.dataframe(counts,hide_index=True,row_height=64,
                     column_config={'Meaning':st.column_config.TextColumn(width='large')})
    else:
        from preprocessing import render
        render(rec,d,x,choose(),folder,plot,cards,config["history"])
elif page=='Model comparison':
    model=choose()
    scores=read(folder/'scores.csv.gz')
    d=scores[scores.model==model]
    custom=st.toggle('Explore a common threshold across folds')
    pred=d.score>=st.slider('Threshold',0.,1.,.5,.01) if custom else d.flag
    st.caption('Exploratory test-set adjustment only.' if custom else 'Using each fold’s validation-selected threshold.')
    tn,fp,fn,tp=confusion_matrix(d.truth,pred,labels=[0,1]).ravel()
    cards(Precision=f'{tp/max(1,tp+fp):.2%}',Recall=f'{tp/(tp+fn):.2%}',F1=f'{2*tp/(2*tp+fp+fn):.2%}',Weighted_cost=int(penalty*fn+fp))
    st.dataframe(pd.DataFrame([[tn,fp],[fn,tp]],index=['Actual other','Actual ventricular'],columns=['Predicted other','Predicted ventricular']))
    a,b=st.columns(2)
    fpr,tpr,_=roc_curve(d.truth,d.score)
    p,r,_=precision_recall_curve(d.truth,d.score,drop_intermediate=True)
    with a:
        st.subheader('ROC')
        plot(px.line(x=fpr,y=tpr,labels={'x':'False positive rate','y':'Recall'}))
    with b:
        st.subheader('Precision vs recall')
        plot(px.line(x=r,y=p,labels={'x':'Recall','y':'Precision'}))
    st.subheader('All models · mean test scores at original thresholds')
    st.dataframe(summary.rename(columns=names),hide_index=True)
elif page=='Explainability':
    st.subheader('Which inputs matter to Joint?')
    st.write('Each feature group was shuffled ten times per test fold. A larger drop in average precision indicates greater reliance on that group.')
    imp=read(folder/'importance.csv')
    plot(px.box(imp,x='block',y='AP_drop',points='all',labels={'block':'Feature group','AP_drop':'Average precision drop'}))
    st.subheader('Robustness to feature noise')
    plot(px.bar(folds.groupby('model')[['F1','noisyF']].mean().rename(columns={'noisyF':'Noisy F1'}).reset_index(),x='model',y=['F1','Noisy F1'],barmode='group'))
else:
    st.subheader('Pooled test results')
    model=choose()
    data=read(folder/'scores.csv.gz')
    d=data[data.model==model]
    tn,fp,fn,tp=confusion_matrix(d.truth,d.flag,labels=[0,1]).ravel()
    cards(Accuracy=f'{(tn+tp)/len(d):.2%}',Precision=f'{tp/max(1,tp+fp):.2%}',Recall=f'{tp/(tp+fn):.2%}',F1=f'{2*tp/(2*tp+fp+fn):.2%}')
    st.caption(f'{len(d):,} test beats across all folds · {fn:,} missed ventricular beats · {fp:,} false alarms')
    if folder!=REF:
        original=read(REF/'folds.csv').groupby('model')[metrics].mean()
        with st.expander('Change from original CEP · fold means'):
            st.caption('For matched beats and consistent cost weights, open Experiment comparison.')
            st.dataframe((summary.set_index('model')[metrics[:-1]]-original[metrics[:-1]]).rename(columns=names))
    st.subheader('Five-fold results')
    st.write('Mean scores across folds, ranked by weighted cost per 1,000 beats.')
    st.dataframe(summary.rename(columns=names),hide_index=True)
    st.subheader('Individual folds · numbered 0–4 in the CEP')
    st.dataframe(folds)
    file=st.selectbox('Export table',['folds.csv','scores.csv.gz','importance.csv','beats.csv.gz','search.csv','perturb.csv','splits.csv'])
    st.download_button('Download '+file,(folder/file).read_bytes(),file_name=file)
