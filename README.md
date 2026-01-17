# Medical Charge Predictor

A machine learning application that predicts medical insurance charges based on demographic and health-related features.

## Live Demo

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/habib-153/Medical-Charge-Predictor)

## Notebook

[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1WR1ABzyeD5iQexyAYMtZ1HvirrbwTOpx?usp=sharing)

## Dataset

[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Description

This application uses a Gradient Boosting machine learning model to estimate medical insurance charges. The predictor takes into account various factors including age, sex, BMI, number of children, smoking status, and geographical region to provide accurate charge estimates.

## Features

- Interactive web interface built with Gradio
- Real-time predictions
- Clean and intuitive user interface
- Supports multiple input parameters for comprehensive prediction

## Input Parameters

The model requires the following inputs:

- **Age**: Patient's age (18-100 years)
- **Sex**: Male or Female
- **BMI**: Body Mass Index
- **Number of Children**: Number of dependents
- **Smoker**: Yes or No
- **Region**: Geographic region (Northeast, Northwest, Southeast, Southwest)

## Installation

1. Clone the repository:

```bash
git clone https://github.com/habib-153/Medical_Charge_Pred.git
cd Medical_Charge_Pred
```

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python app.py
```

The application will start on `http://127.0.0.1:7860`

## Technologies Used

- Python
- Gradio (Web Interface)
- Scikit-learn (Machine Learning)
- Pandas (Data Processing)
- NumPy (Numerical Computing)

## Model Information

The prediction model is trained using Gradient Boosting algorithm on insurance dataset containing demographic and health-related features. The model is saved as `medical_charge_model.pkl`.

### Model Selection

Multiple machine learning models were tested and compared. Gradient Boosting was selected as the final model due to its superior performance:

| Model                 | MAE         | RMSE        | R2 Score   |
| --------------------- | ----------- | ----------- | ---------- |
| **Gradient Boosting** | **2296.42** | **4215.67** | **0.8714** |
| Stacking Regressor    | 2273.47     | 4245.41     | 0.8696     |
| Voting Regressor      | 2593.12     | 4349.38     | 0.8631     |
| Random Forest         | 2569.19     | 4742.41     | 0.8372     |
| Linear Regression     | 3864.02     | 5564.34     | 0.7759     |

Gradient Boosting achieved the best balance with the lowest RMSE and highest R² score, making it ideal for accurate medical charge predictions.

## Files Structure

```
Medical_Charge_Pred/
├── app.py                      # Main application file
├── gb_train.py                 # Model training script
├── medical_charge_model.pkl    # Trained model
├── insurance.csv               # Dataset
├── requirements.txt            # Dependencies
└── README.md                   # Documentation
```

## Usage

1. Enter your demographic and health information in the input fields
2. The prediction updates automatically as you adjust the values
3. Click the "Flag" button to save specific predictions
4. View the estimated medical charge in the output section

## Dataset

The model is trained on a medical insurance dataset containing records with features such as age, sex, BMI, children, smoker status, and region.

**Dataset Source:** [Medical Insurance Dataset on Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## License

This project is open source and available for educational purposes.

## Author

**Habib**

- GitHub: [@habib-153](https://github.com/habib-153)
- Hugging Face: [@habib-153](https://huggingface.co/habib-153)

## Acknowledgments

- Dataset source: Medical Insurance dataset
- Built with Gradio framework
- Deployed on Hugging Face Spaces
