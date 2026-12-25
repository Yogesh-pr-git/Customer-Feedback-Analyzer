
# =====================================================
# CUSTOMER FEEDBACK ANALYZER - FLASK BACKEND
# =====================================================

import os
import re
import joblib
import numpy as np
import nltk
import tensorflow as tf

from flask import Flask, render_template, request, jsonify
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# =====================================================
# 1. FLASK CONFIGURATION
# =====================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")


# =====================================================
# 2. NLTK CONFIGURATION
# =====================================================

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))

stop_words -= {"no", "not", "nor"}

lemmatizer = WordNetLemmatizer()


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

model_path = os.path.join(
    MODEL_DIR,
    "feedback_model.keras"
)

model = tf.keras.models.load_model(
    model_path,
    compile=False
)


# =====================================================
# 4. LOAD LABEL ENCODERS
# =====================================================

sentiment_encoder = joblib.load(
    os.path.join(
        MODEL_DIR,
        "sentiment_encoder.pkl"
    )
)

complaint_encoder = joblib.load(
    os.path.join(
        MODEL_DIR,
        "complaint_encoder.pkl"
    )
)

priority_encoder = joblib.load(
    os.path.join(
        MODEL_DIR,
        "priority_encoder.pkl"
    )
)


print("ANN Model Loaded Successfully!")


# =====================================================
# 5. NLP PREPROCESSING
# Must match train.py preprocessing
# =====================================================

def preprocess_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


# =====================================================
# 6. HOME PAGE
# =====================================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================================
# 7. PREDICTION API
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True) or {}

        feedback = data.get("feedback", "").strip()

        if not feedback:

            return jsonify({

                "error": "Please enter feedback!"

            }), 400

        if not re.search(r"[a-zA-Z]", feedback):

            return jsonify({

                "error": "Please enter valid text feedback."

            }), 400


        # NLP preprocessing

        cleaned_feedback = preprocess_text(feedback)

        if not cleaned_feedback:

            return jsonify({

                "error": "Feedback contains no usable English words."

            }), 400


        # Prepare ANN input
        # Shape: (1, 1)

        input_data = tf.constant(

            [[cleaned_feedback]],

            dtype=tf.string

        )


        # ANN Prediction

        predictions = model.predict(

            input_data,

            verbose=0

        )


        sentiment_prob = predictions[0][0]

        complaint_prob = predictions[1][0]

        priority_prob = predictions[2][0]


        # Get predicted class indexes

        sentiment_index = np.argmax(
            sentiment_prob
        )

        complaint_index = np.argmax(
            complaint_prob
        )

        priority_index = np.argmax(
            priority_prob
        )


        # Decode labels

        sentiment = sentiment_encoder.inverse_transform(

            [sentiment_index]

        )[0]


        complaint_type = complaint_encoder.inverse_transform(

            [complaint_index]

        )[0]


        priority = priority_encoder.inverse_transform(

            [priority_index]

        )[0]


        # Confidence scores

        return jsonify({

            "success": True,

            "sentiment": str(sentiment),

            "complaint_type": str(complaint_type),

            "priority": str(priority),

            "confidence": {

                "sentiment": round(
                    float(np.max(sentiment_prob)) * 100,
                    2
                ),

                "complaint_type": round(
                    float(np.max(complaint_prob)) * 100,
                    2
                ),

                "priority": round(
                    float(np.max(priority_prob)) * 100,
                    2
                )

            }

        })


    except Exception as e:

        print("Prediction Error:", str(e))

        return jsonify({

            "error": "Prediction failed. Please check server logs."

        }), 500


# =====================================================
# 8. RUN FLASK SERVER
# =====================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="127.0.0.1",

        port=5000

    )
