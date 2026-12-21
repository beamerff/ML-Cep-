"""Visual walkthrough of a held-out beat using the CEP's fitted fold model."""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import train

TEAL, BLUE, GOLD = '#51e5cf', '#91acff', '#ffca75'
DESCRIPTIONS = {
    'Stump':'A one-split decision tree tests one learned feature threshold. All 15 inputs are available during fitting.',
    'Gaussian':'Gaussian Naive Bayes compares each feature with its class-specific distribution.',
    'Logistic':'Logistic regression combines 15 standardized features. See the effect of scaling in the final step.',
    'Forest':'The baseline random forest uses waveform and RR features without history comparisons.',
    'Shape':'This forest adds two measurements of how the waveform differs from recent beats.',
    'Timing':'This forest adds two measurements of how early or late the beat is relative to recent beats.',
    'Joint':'This forest combines the waveform and RR interval with both shape and timing history.',
}
NAMES = [f'Bin {i+1}' for i in range(10)] + [
    'Minimum','Maximum','Standard deviation','Mean absolute step','RR interval',
    'Mean shape difference','Largest shape difference','RR ratio','Distance from 1']
NOTES = [
    f'Mean of samples {9*i+1}–{9*i+9} preserves the local voltage in this part of the beat.'
    for i in range(10)] + [
    'Lowest centered voltage measures the deepest dip.',
    'Highest centered voltage measures the tallest peak.',
    'Spread around the mean measures how much the voltage varies.',
    'Mean of 89 absolute changes between adjacent samples measures sharpness.',
    'Seconds since the preceding beat capture the current timing.',
    'Mean of ten absolute bin differences summarizes overall shape change.',
    'Largest absolute bin difference captures a localized change.',
    'Current RR divided by the previous intervals’ median. Below 1 means earlier.',
    'Absolute difference between the ratio and 1 measures timing change in either direction.']

@st.cache_data(max_entries=5)
def record_data(rec,history=8):
    features, _, samples, *_ = train.features(str(rec),history=history)
    ann = train.wfdb.read_annotations(str(train.root/str(rec)),annotator='atr')
    times = ann.sample[np.isin(ann.symbol,list('NLRBAaJSVErFejnQ/f'))]
    return features, samples, times

def windows(x,times,t,history=8):
    # Include the beat before the history so that all RR intervals exist.
    k = np.searchsorted(times,t)
    points = times[k-history-1:k+1]
    raw = x[points[1:,None]+np.arange(-36,54)]
    centered = raw-np.median(raw,axis=1,keepdims=True)
    return raw,centered,centered.reshape(history+1,10,9).mean(axis=2),np.diff(points)/360

def line_chart(axis,unit):
    fig=go.Figure()
    fig.update_layout(xaxis_title=axis,yaxis_title=unit,hovermode='x unified',
                      legend=dict(orientation='h',y=-.26))
    return fig

def render(rec,d,x,model,folder,plot,cards,history=8):
    i=st.slider('Eligible beat',1,len(d),1,key=f'beat_{rec}')-1
    row=d.iloc[i]
    t,fold=int(row['sample']),int(row.fold)
    matrix,samples,times=record_data(rec,history)
    if samples[i]!=t:
        st.error('This beat does not match the selected recording. Check the result source.')
        return
    # Only load the local CEP model for the held-out fold.
    fitted,cols,threshold=joblib.load(folder.parent/'models'/f'{model}{fold}.joblib')
    raw,w,bins,rr=windows(x,times,t,history)
    selected=matrix[i,cols].reshape(1,-1)
    logistic=model=='Logistic'
    vector=fitted[:-1].transform(selected) if logistic else selected
    st.write(DESCRIPTIONS[model])
    cards(Beat=f'{i+1:,}',Reference=row.symbol,Time=f'{t/360:.3f} s',Inputs=len(cols))
    st.caption(f'Fold {fold+1} of 5 · The reference symbol is the annotation used for evaluation. It is excluded from the input vector.')
    st.subheader('1 · Extract one heartbeat')
    st.write('The annotation marks time zero. The shaded window holds 36 samples before it and 54 starting at it. At 360 samples per second this covers 250 ms.')
    offsets=np.arange(max(-270,-t),min(271,len(x)-t))
    fig=line_chart('Time from annotation (ms)','MLII (mV)')
    fig.add_scatter(x=offsets/.36,y=x[t+offsets],line_color=BLUE,showlegend=False)
    fig.add_vrect(x0=-100,x1=150,fillcolor=TEAL,opacity=.17,line_width=0)
    fig.add_vline(x=0,line_dash='dot',line_color=TEAL)
    plot(fig,260)

    st.subheader('2 · Center the signal')
    ms=np.arange(-36,54)/.36
    median=np.median(raw[-1])
    st.write(f'Subtract the window median ({median:.4f} mV) from every sample. This removes a constant voltage offset while preserving the shape.')
    fig=line_chart('Time from annotation (ms)','Voltage (mV)')
    fig.add_scatter(x=ms,y=raw[-1],name='Original',line_color=BLUE)
    fig.add_scatter(x=ms,y=w[-1],name='Centered',line_color=TEAL)
    plot(fig,300)

    st.subheader('3 · Summarize the waveform')
    st.write('Each group of nine samples spans 25 ms. Its mean becomes one input. Four more inputs describe the peaks, spread and sharpness of the full centered window.')
    fig=line_chart('Time from annotation (ms)','Centered voltage (mV)')
    fig.add_scatter(x=ms,y=w[-1],name='Centered',line_color=TEAL)
    fig.add_scatter(x=np.arange(-100,151,25),y=np.r_[bins[-1],bins[-1,-1]],name='Bin means',
                    line=dict(shape='hv',color=GOLD,width=3))
    fig.update_xaxes(dtick=25)
    plot(fig,300)

    st.subheader(f'4 · Compare with prior beats · History length {history}')
    st.caption('The history includes warm-up beats before the first selectable beat. Gray lines show individual earlier beats. The comparison uses the median of each bin separately.')
    shape=15 in cols
    timing=17 in cols
    st.markdown('**Shape history** · '+('Two inputs used' if shape else 'Shown for context only'))
    fig=line_chart('Bin number','Mean voltage (mV)')
    ids=np.arange(1,11)
    baseline=np.median(bins[:-1],axis=0)
    diff=np.abs(bins[-1]-baseline)
    for j,y in enumerate(bins[:-1]):
        fig.add_scatter(x=ids,y=y,name=f'Beat −{history-j}',line=dict(color='#8295ab',width=1),
                        opacity=.5,showlegend=False,mode='lines')
    fig.add_scatter(x=ids,y=baseline,name='History median',line=dict(color=GOLD,dash='dash'))
    fig.add_scatter(x=ids,y=bins[-1],name='Current beat',line_color=TEAL)
    fig.update_xaxes(dtick=1)
    plot(fig,330)
    st.write(f'Absolute differences average **{diff.mean():.4f} mV**. The largest is **{diff.max():.4f} mV** in bin {diff.argmax()+1}.')
    st.markdown('**Timing** · Current RR used by all models · '+('Two history inputs used' if timing else 'History shown for context only'))
    ref=np.median(rr[:-1])
    ratio=rr[-1]/ref
    fig=line_chart('Beat relative to selection','RR interval (s)')
    fig.add_bar(x=[f'−{i}' for i in range(history,0,-1)]+['Current'],y=rr,
                marker_color=[BLUE]*history+[TEAL],showlegend=False)
    fig.add_hline(y=ref,line_color=GOLD,line_dash='dash')
    fig.update_xaxes(type='category')
    plot(fig,265)
    st.write(f'RR is the time between consecutive beat annotations. Current RR **{rr[-1]:.4f} s** ÷ previous median **{ref:.4f} s** (dashed line) = **{ratio:.4f}**. Its distance from 1 is **{abs(ratio-1):.4f}**.')

    st.subheader(f'5 · Build the {model} input')
    st.write('The table follows the saved model’s input order. Voltage features use mV, RR uses seconds and ratios have no units.')
    table=pd.DataFrame({'Feature':[NAMES[c] for c in cols],'Raw value':selected[0]})
    if logistic:
        st.info('The fitted scaler subtracts each training-fold mean and divides by its training scale. The classifier receives these standardized values.')
        table['Train mean']=fitted[0].mean_
        table['Scale']=fitted[0].scale_
        table['Scaled input']=vector[0]
    table['How to read it']=[NOTES[c] for c in cols]
    st.dataframe(table,hide_index=True,row_height=68,height=500,
                 column_config={'How to read it':st.column_config.TextColumn(width='medium')})
    st.markdown(f'**Final classifier input · 1 × {len(cols)}**')
    st.code(str(vector[0].tolist()),language=None,wrap_lines=True)
    score=fitted.predict_proba(selected)[0,1]
    cards(Score=f'{score:.4f}',Threshold=f'{threshold:.2f}',Prediction='Ventricular' if score>=threshold else 'Other')
    st.caption('The fitted model flags the beat when its unrounded score reaches the validation threshold.')
