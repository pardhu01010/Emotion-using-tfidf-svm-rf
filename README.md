# Text Emotion Prediction

This project is a machine learning application designed to predict the emotion behind a given text. It involves training various machine learning models (Logistic Regression, Support Vector Machine, and Random Forest) to classify text into different emotion categories. It also provides a command-line interface (CLI) tool to interact with the best-performing trained model.

## Features

- **Text Preprocessing:** Cleans input text by removing user handles and stop words using the `neattext` library.
- **Model Training & Evaluation:** Trains and evaluates Logistic Regression, Support Vector Machine (SVM), and Random Forest classifiers using `scikit-learn` pipelines.
- **Emotion Prediction:** A CLI tool that allows users to type in sentences and instantly receive an emotion prediction.
- **Visual Output:** Enhances the prediction output with relevant emojis and displays the prediction confidence score.

## File Structure

- **`emotion_analy.py`**: The script used to train the machine learning models. It loads an emotion dataset (`emotion_dataset.csv`), performs exploratory data analysis (EDA), preprocesses the text, trains multiple models using Count/TF-IDF Vectorizers, and exports the trained SVM model as a pickle file (`text_emotion.pkl`).
- **`main.py`**: The main user-facing script. It loads the pre-trained model (`text_emotion.pkl`) and runs an interactive command-line loop where users can input text and see the predicted emotion, confidence score, and a corresponding emoji.
- **`text_emotions_to_test_model.txt`**: A text file containing curated test sentences for various emotions (e.g., Anger, Disgust, Fear, Happy, Joy, Neutral, Sadness, Shame, Surprise). These sentences can be used as inputs in `main.py` to verify the model's accuracy.
- **`text_emotion.pkl`**: (Generated after running `emotion_analy.py`) The saved Support Vector Machine (SVM) pipeline model used by `main.py` for predictions.
- **`emotion_dataset.csv`**: (Required but not included in the repository by default) The dataset containing text and their corresponding emotion labels, used by `emotion_analy.py` for training the models.

## Prerequisites

To run this project, you need Python installed on your system along with the following libraries:

- `pandas`
- `numpy`
- `seaborn`
- `scikit-learn`
- `joblib`
- `neattext`

You can install the required packages using pip:

```bash
pip install pandas numpy seaborn scikit-learn joblib neattext
```

## How to Use

### 1. Train the Model
Ensure you have the `emotion_dataset.csv` file in the same directory.
Run the training script to generate the trained model:
```bash
python emotion_analy.py
```
This will train the models and save the SVM model as `text_emotion.pkl`.

### 2. Run the Prediction Tool
Once the model is saved, you can run the interactive CLI tool:
```bash
python main.py
```
You will be prompted to enter text. Enter any sentence, and the tool will output the predicted emotion, an emoji, and the confidence score. Type `exit` to stop the interaction.

### 3. Testing with Sample Data
You can copy and paste sentences from `text_emotions_to_test_model.txt` into the interactive prompt of `main.py` to see how well the model categorizes different types of emotional text.
