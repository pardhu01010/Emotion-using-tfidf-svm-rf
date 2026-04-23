import joblib
import neattext.functions as nfx
import numpy as np

# Load the saved model
loaded_model = joblib.load("text_emotion.pkl")

# Define a dictionary to map emotions to emojis
emotions_emoji_dict = {
    'joy': '😀',
    'sadness': '😢',
    'fear': '😨',
    'anger': '😠',
    'surprise': '😲',
    'neutral': '😐',
    'disgust': '🤢',
    'shame': '😳'
}

# Function to preprocess the input text
def preprocess_text(text):
    cleaned_text = nfx.remove_userhandles(text)  # Remove user handles
    cleaned_text = nfx.remove_stopwords(cleaned_text)  # Remove stopwords
    return cleaned_text

# Function to predict emotions
def predict_emotions(docx):
    results = loaded_model.predict([docx])
    return results[0]

# Function to get prediction probabilities
def get_prediction_proba(docx):
    results = loaded_model.predict_proba([docx])
    return results

# Main program
def main():
    print("Welcome to the Emotion Prediction Tool!")
    print("Type 'exit' to stop the interaction.")

    while True:
        # User input
        user_input = input("Enter the text to predict the emotion: ")

        # Check if the user wants to exit
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break

        # Preprocess the input text
        cleaned_input = preprocess_text(user_input)

        # Predict emotion and probabilities
        prediction = predict_emotions(cleaned_input)
        probability = get_prediction_proba(cleaned_input)

        # Get the emoji for the predicted emotion
        emoji_icon = emotions_emoji_dict.get(prediction, '🤔')  # Default emoji if not found

        # Display results
        print(f"\nOriginal Text: {user_input}")
        print(f"Prediction: {prediction} {emoji_icon}")
        print(f"Confidence: {np.max(probability):.2f}")  # Display the confidence score

if __name__ == '__main__':
    main()
