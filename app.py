import gradio as gr
import pandas as pd
import numpy as np
import pickle

#load
with open('medical_charge_model.pkl', 'rb') as f:
    model = pickle.load(f)


def predict_charge(age, sex, bmi, children, smoker, region):
    input_df = pd.DataFrame([
        [age, sex, bmi, children, smoker, region]
    ],
        columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region']
    )

    prediction = model.predict(input_df)
    return f"Predicted Medical Charge: ${prediction[0]:.2f}"

inputs = [
    gr.Number(label='Age'),
    gr.Radio(choices=['male', 'female'], label='Sex'),
    gr.Number(label='BMI'),
    gr.Number(label='Number of Children'),
    gr.Radio(choices=['yes', 'no'], label='Smoker'),
    gr.Dropdown(choices=['northeast', 'northwest', 'southeast', 'southwest'], label='Region'),
]

app = gr.Interface(
    fn=predict_charge,
    inputs=inputs,
    outputs=gr.Textbox(label="Predicted Medical Charge"),
    title="Medical Charge Predictor",
    description="Predict the medical insurance charge based on demographic and health-related features."
)

app.launch()