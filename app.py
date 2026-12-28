import json
import os
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from train import FEATURES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Student Performance Lab', page_icon='🎓', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family: 'DM Sans', sans-serif; }
[data-testid="stAppViewContainer"] { background: radial-gradient(circle at 95% 0%, #d8efe8 0%, transparent 30%), #f4f6f1; color: #18342e; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1400px; padding-top: 2rem; }
.hero { background: linear-gradient(110deg,#123d35,#246e5f); padding: 2.2rem 2.5rem; border-radius: 24px; color: white; margin-bottom: 1.4rem; position: relative; overflow: hidden; }
.hero:after { content: ''; position: absolute; right: -55px; top: -120px; width: 330px; height: 330px; border: 55px solid rgba(197,235,168,.12); border-radius: 50%; }
.hero .eyebrow { font-size: .7rem; letter-spacing: .2em; font-weight: 700; color: #c9ebac; }
.hero h1 { color: white; font-family: 'Manrope',sans-serif; font-size: clamp(2rem,4vw,3.3rem); line-height: 1.1; margin: .55rem 0; padding: 0; }
.hero p { color: #d3e8e0; max-width: 620px; margin: 0; }
div[data-testid="stMetric"] { background: white; border: 1px solid #e4ebe4; border-radius: 18px; padding: 20px; box-shadow: 0 8px 26px rgba(26,64,50,.045); }
div[data-testid="stMetricValue"] { color: #163d35; font-family: 'Manrope',sans-serif; font-weight: 800; }
div[data-testid="stMetricLabel"] { color: #6d8078; }
.stTabs [data-baseweb="tab-list"] { gap: 12px; border-bottom: 1px solid #dce6de; }
.stTabs [data-baseweb="tab"] { padding: 12px 18px; font-weight: 700; color: #60776d; }
.stTabs [aria-selected="true"] { color: #155d4d !important; }
div[data-testid="stForm"] { background: #fff; border: 1px solid #e0eae2; border-radius: 20px; padding: 24px; }
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] { background: #176c58; border: 0; border-radius: 10px; }
.insight-banner { background: linear-gradient(115deg, #edf6df, #e5f4ef); border: 1px solid #d5e9d9; border-radius: 18px; padding: 20px 24px; color: #31584a; margin: 1rem 0; }
.insight-banner strong { display: block; color: #174b3d; font-size: 1.1rem; margin-bottom: 4px; }
.stDownloadButton button { border-radius: 10px; border-color: #b8d8ca; color: #155d4d; }
h2,h3 { font-family: 'Manrope',sans-serif; color: #183d34; }
@media(max-width: 600px) { .hero { padding: 1.5rem; } .block-container { padding-top: 1rem; } }
</style><div class="hero"><div class="eyebrow">THE LEARNING INTELLIGENCE STUDIO</div><h1>Every learner has a story.</h1><p>Explore the patterns behind student performance and turn data into opportunities for support.</p></div>''', unsafe_allow_html=True)
model_path = ROOT / 'models' / 'models.joblib'
if not model_path.exists():
    st.error('Models are missing. Run `python train.py` from the project folder first.')
    st.stop()
bundle = joblib.load(model_path)
metrics = json.loads((ROOT / 'models' / 'metrics.json').read_text())
data = pd.read_csv(ROOT / 'data' / 'student_learning_analytics_dataset.csv')

@st.cache_resource
def database(url):
    from sqlalchemy import create_engine
    return create_engine(url, pool_pre_ping=True)

url = os.environ.get('DATABASE_URL', '')
tabs = st.tabs(['Overview', 'Predict', 'What-if simulator', 'Model evaluation', 'Prediction history'])
with tabs[0]:
    st.markdown('### The big picture')
    filter_label = st.selectbox('Explore cohort', ['All students', 'At risk', 'Not at risk'], key='cohort_filter')
    cohort = data if filter_label == 'All students' else data[data.at_risk == (1 if filter_label == 'At risk' else 0)]
    a,b,c,d = st.columns(4)
    a.metric('STUDENT RECORDS', f'{len(cohort):,}')
    b.metric('AVERAGE ATTENDANCE', f'{cohort.attendance.mean():.1f}%')
    c.metric('RISK-LABELLED', f'{cohort.at_risk.mean():.1%}')
    d.metric('MEAN PREVIOUS GRADE', f'{cohort.previous_grade.mean():.1f}')
    st.write('')
    left,right = st.columns(2)
    with left:
        fig = px.histogram(cohort.assign(Risk=cohort.at_risk.map({0:'Not at risk',1:'At risk'})), x='attendance', color='Risk', barmode='overlay', opacity=.82, nbins=20, title='Attendance distribution', color_discrete_map={'Not at risk':'#2b9276','At risk':'#e5976e'}, labels={'attendance':'Attendance (%)'})
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#44645a', legend_title_text='', margin=dict(l=10,r=10,t=50,b=10))
        fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor='#e4ebe5')
        st.plotly_chart(fig, use_container_width=True)
    with right:
        importance = pd.DataFrame({'Feature': list(metrics['feature_importance']), 'Importance': list(metrics['feature_importance'].values())}).sort_values('Importance')
        importance['Feature'] = importance['Feature'].str.replace('_', ' ').str.title()
        fig = px.bar(importance, x='Importance', y='Feature', orientation='h', title='What influences the risk model?', color_discrete_sequence=['#2b9276'])
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#44645a', margin=dict(l=10,r=10,t=50,b=10))
        fig.update_xaxes(gridcolor='#e4ebe5'); fig.update_yaxes(title='')
        st.plotly_chart(fig, use_container_width=True)
    st.caption('Feature importance describes the trained model overall, not the cause of an individual student outcome.')
    st.markdown('<div class="insight-banner"><strong>See the whole learning picture</strong>Explore attendance and prior grades together to understand the range of profiles in the sample cohort.</div>', unsafe_allow_html=True)
    scatter = px.scatter(cohort, x='attendance', y='previous_grade', color=cohort.at_risk.map({0: 'Not at risk', 1: 'At risk'}), opacity=.6, color_discrete_map={'Not at risk':'#2b9276', 'At risk':'#e5976e'}, labels={'attendance':'Attendance (%)', 'previous_grade':'Previous grade', 'color':'Risk label'}, title='Attendance and previous grade')
    scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#44645a', margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(scatter, use_container_width=True)
    st.info('The provided dataset contains risk labels. Final-score targets are generated synthetically for demonstration, so predicted scores are not validated real-world outcomes.')
with tabs[1]:
    st.subheader('Predict a student outcome')
    st.caption('Enter a student profile to explore the score and risk models together.')
    with st.form('prediction'):
        name = st.text_input('Student name', value='Demo student', max_chars=120)
        cols = st.columns(3)
        values = {}
        labels = {'attendance':'Attendance (%)','assignment_score':'Assignment score','quiz_score':'Quiz score','midterm_score':'Midterm score','study_hours_per_week':'Study hours per week','lms_logins_per_week':'LMS logins per week','video_completion_rate':'Video completion (%)','discussion_posts':'Discussion posts','previous_grade':'Previous grade'}
        for i, key in enumerate(FEATURES):
            maximum = 168.0 if key == 'study_hours_per_week' else 100.0
            values[key] = cols[i % 3].number_input(labels[key], min_value=0.0, max_value=maximum, value=float(min(max(data[key].median(), 0), maximum)), step=1.0)
        submitted = st.form_submit_button('Run prediction', type='primary')
    if submitted:
        row = pd.DataFrame([values], columns=FEATURES)
        score = float(bundle['regressor'].predict(row)[0])
        risk = float(bundle['classifier'].predict_proba(row)[0][list(bundle['classifier'].classes_).index(1)])
        label = 'At risk' if risk >= 0.5 else 'Not at risk'
        st.session_state['last_prediction'] = {'score': score, 'risk': risk, 'label': label, 'values': values.copy(), 'name': name.strip() or 'Demo student'}
        if url and name.strip():
            try:
                from sqlalchemy import text
                with database(url).begin() as connection:
                    connection.execute(text('INSERT INTO predictions (student_name, features, predicted_score, risk_probability, risk_label, model_version) VALUES (:name, :features, :score, :risk, :label, :version)'), {'name':name.strip(), 'features':json.dumps(values), 'score':score, 'risk':risk, 'label':label, 'version':bundle['version']})
                st.success('Prediction saved to MySQL.')
            except Exception:
                st.error('Prediction calculated, but saving failed. Check the database configuration and schema.')
        elif not url:
            st.info('Set DATABASE_URL to save predictions to MySQL.')
    if 'last_prediction' in st.session_state:
        result = st.session_state['last_prediction']
        score, risk, label = result['score'], result['risk'], result['label']
        st.markdown('### Your prediction snapshot')
        a,b,c = st.columns(3)
        a.metric('Predicted score', f'{score:.1f} / 100')
        b.metric('Estimated risk probability', f'{risk:.1%}')
        c.metric('Risk classification', label)
        st.progress(min(max(risk, 0.0), 1.0), text=f'Estimated model risk: {risk:.0%}')
        st.markdown('**Suggested next step**')
        st.write('Review attendance, coursework and study habits together with the student and identify support they find useful.' if risk >= 0.5 else 'Continue checking in with the student and maintain the learning routines that are working.')
        report = {'student_name': result['name'], **result['values'], 'predicted_score': round(score, 2), 'risk_probability': round(risk, 4), 'risk_label': label, 'model_version': bundle['version']}
        st.download_button('Download prediction report (CSV)', pd.DataFrame([report]).to_csv(index=False).encode('utf-8'), file_name='student_prediction.csv', mime='text/csv')
        st.caption('Score prediction uses synthetic targets. Risk probability is a model output, not a guarantee. Use for demonstration and human review only.')
with tabs[2]:
    st.subheader('Explore a different scenario')
    st.caption('Adjust three factors to compare model outputs. This is a simulation, not a promise of a particular outcome.')
    if 'last_prediction' not in st.session_state:
        st.info('Run a prediction first to create your baseline.')
    else:
        base = st.session_state['last_prediction']
        baseline = base['values']
        a, b, c = st.columns(3)
        attendance = a.slider('Attendance (%)', 0.0, 100.0, float(baseline['attendance']), 1.0)
        study = b.slider('Study hours per week', 0.0, 168.0, float(baseline['study_hours_per_week']), 1.0)
        assignments = c.slider('Assignment score', 0.0, 100.0, float(baseline['assignment_score']), 1.0)
        scenario = dict(baseline, attendance=attendance, study_hours_per_week=study, assignment_score=assignments)
        scenario_frame = pd.DataFrame([scenario], columns=FEATURES)
        new_score = float(bundle['regressor'].predict(scenario_frame)[0])
        new_risk = float(bundle['classifier'].predict_proba(scenario_frame)[0][list(bundle['classifier'].classes_).index(1)])
        a,b,c = st.columns(3)
        a.metric('Scenario predicted score', f'{new_score:.1f}', f"{new_score - base['score']:+.1f} points")
        b.metric('Scenario risk probability', f'{new_risk:.1%}', f"{(new_risk - base['risk'])*100:+.1f} percentage points", delta_color='inverse')
        c.metric('Scenario classification', 'At risk' if new_risk >= .5 else 'Not at risk')
        st.caption('Comparisons reflect model behavior only. They do not establish that changing a factor causes a change in outcomes.')
with tabs[3]:
    st.subheader('Held-out test set')
    st.caption(f"{metrics['train_rows']} training records · {metrics['test_rows']} test records · scikit-learn {metrics['sklearn_version']}")
    st.markdown('**Score regression** · synthetic targets')
    a,b,c=st.columns(3)
    for col, key in zip((a,b,c), ('mae','rmse','r2')): col.metric(key.upper(), f"{metrics['regression'][key]:.3f}")
    st.markdown('**Risk classification**')
    cols=st.columns(5)
    for col,key in zip(cols, ('accuracy','precision','recall','f1','roc_auc')): col.metric(key.upper(), f"{metrics['classification'][key]:.3f}")
    matrix=metrics['classification']['confusion_matrix']
    st.dataframe(pd.DataFrame(matrix, index=['Actual: not at risk','Actual: at risk'], columns=['Predicted: not at risk','Predicted: at risk']))
    st.plotly_chart(px.imshow(matrix, text_auto=True, x=['Predicted: not at risk', 'Predicted: at risk'], y=['Actual: not at risk', 'Actual: at risk'], color_continuous_scale=['#edf6df', '#176c58'], title='Classification confusion matrix', labels={'color':'Students'}), use_container_width=True)
with tabs[4]:
    if not url:
        st.info('Configure DATABASE_URL and run schema.sql to enable MySQL prediction history.')
    else:
        try:
            from sqlalchemy import text
            with database(url).connect() as connection:
                history = pd.read_sql(text('SELECT id, created_at, student_name, predicted_score, risk_probability, risk_label, model_version FROM predictions ORDER BY id DESC LIMIT 200'), connection)
            st.dataframe(history, use_container_width=True)
        except Exception as exc:
            st.error(f'Could not load prediction history: {exc}')
