"""Configuration controls and paired evaluation of exported test predictions."""
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from sklearn.metrics import average_precision_score
from src.config import BASELINE, LIMITS, depths, settings

LABELS={'seed':'Random seed','trees':'Trees per forest','depth':'Maximum tree depth',
        'history':'History length (beats)','penalty':'False-negative penalty'}

def config_for(folder):
    path=folder.parent/'config.json'
    if path.exists():
        return settings(json.loads(path.read_text()))
    return BASELINE | {'name':'Legacy baseline'}

def configure(active):
    st.subheader('Experiment settings')
    st.caption('Original CEP stays unchanged. Each run saves its own models, settings and predictions.')
    def reset():
        for key,value in BASELINE.items():
            st.session_state['exp_'+key]=value
    saved=st.session_state.get('running_config',BASELINE) if active else st.session_state.get('draft',BASELINE)
    for key,value in saved.items():
        st.session_state.setdefault('exp_'+key,value)
    st.button('Restore baseline settings',on_click=reset,disabled=active)
    name=st.text_input('Experiment name',key='exp_name',max_chars=60,disabled=active).strip()
    config={'name':name}
    cols=st.columns(2)
    for i,(k,title) in enumerate(LABELS.items()):
        config[k]=cols[i%2].number_input(title,*LIMITS[k],step=1,key='exp_'+k,disabled=active,
                                        help=f'Original CEP = {BASELINE[k]}')
    lo,hi=depths(config['depth'])
    st.caption(f'Forests test depths {lo} and {hi}. Seed controls patient splits and tree randomness. History changes the warm-up period for all models. Each missed beat costs {config["penalty"]} false alarms during threshold selection.')
    changes=[f'{title} {BASELINE[k]} → {config[k]}' for k,title in LABELS.items() if BASELINE[k]!=config[k]]
    st.info(' · '.join(changes) if changes else 'These settings reproduce the original CEP configuration.')
    if not name:
        st.warning('Enter a name to start training.')
    st.session_state.draft=config.copy()
    return config

@st.cache_data(max_entries=6)
def predictions(folder):
    data=pd.read_csv(folder/'scores.csv.gz',usecols=['model','record','sample','truth','flag','score'])
    return data.set_index(['model','record','sample'],verify_integrity=True).sort_index()

def evaluate(data,penalty):
    rows=[]
    for model,d in data.groupby(level='model'):
        y=d.truth.to_numpy()
        f=d.flag.to_numpy()
        tp=int(y@f)
        fn=int(y.sum()-tp)
        fp=int(f.sum()-tp)
        rows.append({'Model':model,'Accuracy':1-(fn+fp)/len(y),'Precision':tp/max(1,tp+fp),
            'Recall':tp/max(1,tp+fn),'F1':2*tp/max(1,2*tp+fp+fn),
            'Average precision':average_precision_score(y,d.score),
            'Missed beats':fn,'False alarms':fp,'Cost / 1,000':1000*(penalty*fn+fp)/len(y)})
    return pd.DataFrame(rows).set_index('Model')

@st.cache_data(max_entries=8)
def paired(a,b):
    left,right=predictions(a),predictions(b)
    if not left.index.equals(right.index):
        common=left.index.intersection(right.index)
        left,right=left.loc[common],right.loc[common]
    if not left.truth.equals(right.truth):
        raise ValueError('Reference labels differ across sources.')
    result=[]
    for frame,path in [(left,a),(right,b)]:
        stats=evaluate(frame,BASELINE['penalty'])
        stats['Fit time (s)']=pd.read_csv(path/'folds.csv').groupby('model').fit.sum()
        result.append(stats)
    return *result,(left.flag!=right.flag).groupby(level='model').sum(),len(left.loc['Joint'])

def compare(sources,source,plot):
    st.write('Compare two completed runs on the same held-out beats. A defaults to the original CEP.')
    if len(sources)<2:
        st.info('Complete a run in Live training to compare it with the baseline.')
        return
    left,right=st.columns(2)
    a=left.selectbox('A · Reference',list(sources))
    choices=[s for s in sources if s!=a]
    b=right.selectbox('B · Experiment',choices,index=choices.index(source) if source in choices else 0)
    paths=[sources[a],sources[b]]
    configs=list(map(config_for,paths))
    table=pd.DataFrame([{title:c[k] for k,title in LABELS.items()} for c in configs],index=['A','B']).T
    with st.expander('Training settings',expanded=True):
        st.dataframe(table)
        if table.A.equals(table.B):
            st.caption('Identical settings can reproduce the same scores. Execution times can still vary.')
        if configs[0]['seed']!=configs[1]['seed']:
            st.caption('Different seeds change patient splits. Score differences also reflect the training patients in each fold.')
    x,y,changed,n=paired(*paths)
    st.subheader('Pooled test performance')
    st.caption(f'{n:,} shared beats per model, matched by record and sample. Both costs use the original 10× missed-beat penalty. Fit time sums the five selected fits per model.')
    model=st.selectbox('Inspect classifier',x.index.tolist(),index=x.index.tolist().index('Joint'))
    rates=list(x.columns[:5])
    cols=st.columns(3)
    for col,key in zip(cols,['Precision','Recall','F1']):
        col.metric('B · '+key,f'{y.loc[model,key]:.2%}',f'{100*(y.loc[model,key]-x.loc[model,key]):+.2f} pp')
    st.caption(f'{changed[model]:,} predictions changed class for {model}. Deltas show B minus A. Rate changes are in percentage points (pp).')
    rows=[]
    for key in x:
        v,w=x.loc[model,key],y.loc[model,key]
        rate=key in rates
        fmt='.2%' if rate else ',.3f' if key in ['Cost / 1,000','Fit time (s)'] else ',.0f'
        delta=(w-v)*(100 if rate else 1)
        rows.append([key,format(v,fmt),format(w,fmt),f'{delta:+.3f}'+(' pp' if rate else ''),
                     'Same' if abs(delta)<.0005 else 'Improved' if (delta>0)==rate else 'Worse'])
    st.dataframe(pd.DataFrame(rows,columns=['Metric','A','B','Change','Result']),hide_index=True)
    st.subheader('All seven classifiers')
    metric=st.selectbox('Compare metric',list(x.columns),index=3)
    chart=pd.DataFrame({'A':x[metric],'B':y[metric]}).reset_index()
    fig=px.bar(chart,x='Model',y=['A','B'],barmode='group',labels={'value':metric,'variable':'Run'},
               color_discrete_sequence=['#91acff','#51e5cf'])
    if metric in rates:
        fig.update_yaxes(tickformat='.0%',range=[0,1.05])
    plot(fig)
    st.caption('Higher is better.' if metric in rates else 'Lower is better.')
    export=pd.concat({'A':x,'B':y,'B minus A':y-x},names=['Run'])
    st.download_button('Download comparison CSV',export.assign(Reference=a,Experiment=b,Shared_beats=n).to_csv(),'comparison.csv')
