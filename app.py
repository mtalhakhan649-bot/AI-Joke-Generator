#  AI Joke Generator
# Developed by Muhammad Talha Khan
# Flask + TensorFlow + LSTM
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import numpy as np
import pickle

# Create Flask Application
app = Flask(__name__)

# Load Trained Model
model = load_model("best_lstm_joke_model.keras")


# Load Tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Reverse Dictionary (Index → Word)
index_to_word = {
    index: word
    for word, index in tokenizer.word_index.items()
}


# Maximum Sequence Length
# Use the same value used during training
MAX_SEQUENCE_LENGTH = 46

# Joke Generation Function

def predict_next_words(
        model,
        tokenizer,
        text,
        max_sequence_length,
        num_words=30,
        temperature=0.6
):

    generated = 0
    attempts = 0

    while generated < num_words and attempts < num_words * 3:

        attempts += 1

        # Convert text into sequence
        token_list = tokenizer.texts_to_sequences([text])[0]

        # Pad sequence
        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_length - 1,
            padding="pre"
        )

        # Predict next word probabilities
        prediction = model.predict(token_list, verbose=0)[0]

        # Temperature Sampling
        prediction = np.asarray(prediction).astype("float64")
        prediction = np.log(prediction + 1e-10) / temperature
        prediction = np.exp(prediction)
        prediction = prediction / np.sum(prediction)

        # Sample next word
        predicted_index = np.random.choice(
            len(prediction),
            p=prediction
        )

        # Convert index to word
        output_word = index_to_word.get(predicted_index, "")

        # Ignore invalid predictions
        if output_word in ["", "<OOV>"]:
            continue

        # Append word
        text += " " + output_word

        generated += 1

    return text


# Home Route
@app.route("/", methods=["GET", "POST"])
def home():

    generated_text = ""

    if request.method == "POST":

        user_input = request.form["user_input"].strip()

        if user_input != "":

            try:

                generated_text = predict_next_words(
                    model=model,
                    tokenizer=tokenizer,
                    text=user_input,
                    max_sequence_length=MAX_SEQUENCE_LENGTH,
                    num_words=30,
                    temperature=0.6
                )

            except Exception as e:

                generated_text = f"Error: {str(e)}"

    return render_template(
        "index.html",
        generated_text=generated_text
    )

# Run Flask Server
if __name__ == "__main__":
    app.run(debug=True)