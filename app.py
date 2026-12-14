from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title='Iris Classifier', page_icon='🌸')

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name('model.joblib'))

model = load_model()
labels = ['Setosa', 'Versicolor', 'Virginica']
st.title('Класифікатор ірисів')
st.write('Введіть розміри квітки в сантиметрах, щоб отримати прогноз виду.')
with st.form('iris'):
    a = st.slider('Довжина чашолистка, см', 4.3, 7.9, 5.1, 0.1)
    b = st.slider('Ширина чашолистка, см', 2.0, 4.4, 3.5, 0.1)
    c = st.slider('Довжина пелюстки, см', 1.0, 6.9, 1.4, 0.1)
    d = st.slider('Ширина пелюстки, см', 0.1, 2.5, 0.2, 0.1)
    submitted = st.form_submit_button('Класифікувати')
if submitted:
    features = [[a, b, c, d]]
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    st.success(f'Прогноз: {labels[prediction]}')
    st.metric('Ймовірність за моделлю', f'{probabilities.max():.1%}')
    st.caption('Це оцінка моделі, а не гарантія правильної класифікації.')
