import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
st.title('Customer Complaint Management')
st.caption('Prototype trained on a small illustrative dataset. Human review is required.')
data={'Billing':['incorrect invoice amount','charged twice for order','refund not received','wrong payment deduction','unexpected subscription fee'],'Technical':['app crashes on login','website not loading','password reset fails','software error on dashboard','cannot access account'],'Delivery':['parcel arrived late','package missing','wrong item delivered','shipment tracking unavailable','order not received'],'Product':['item arrived damaged','product quality poor','device stopped working','broken screen on arrival','defective product']}
texts=[t for items in data.values() for t in items]; labels=[k for k,items in data.items() for t in items]
model=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(random_state=42)).fit(texts,labels)
if 'records' not in st.session_state: st.session_state.records=[]
t=st.text_area('Enter complaint')
if st.button('Classify') and t.strip():
    cat=model.predict([t])[0]; score=max(model.predict_proba([t])[0]); urgent=any(w in t.lower() for w in ['fraud','fire','unsafe','urgent','stolen','injury'])
    priority='High — review promptly' if urgent else 'Normal — review manually'
    st.write('Suggested department:',cat); st.write('Priority:',priority); st.write(f'Model probability: {score:.0%} (not calibrated)')
    if score<.55: st.warning('Low confidence: manual routing recommended.')
    st.session_state.records.append({'Department':cat,'Priority':priority})
if st.session_state.records:
    df=pd.DataFrame(st.session_state.records); st.dataframe(df); st.bar_chart(df.Department.value_counts())
