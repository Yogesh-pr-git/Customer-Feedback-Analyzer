
# ============================================================
# CUSTOMER FEEDBACK ANALYZER
# EDA + NLP + ANN + CLASS WEIGHTING + TUNING
# ============================================================

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    TextVectorization,
    Embedding,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    Callback,
    ReduceLROnPlateau
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

np.random.seed(42)
tf.random.set_seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("EDA", exist_ok=True)

print("\nCUSTOMER FEEDBACK ANALYZER")
print("=" * 60)


# ============================================================
# 2. NLTK DOWNLOAD
# ============================================================

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))

# Preserve negative words
stop_words -= {"no", "not", "nor"}

lemmatizer = WordNetLemmatizer()


# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv("dataset.csv")

print("\nDataset Loaded Successfully!")

print("\nOriginal Dataset Shape:", df.shape)

# Support both feedback column names

if "feedback" in df.columns:
    feedback_column = "feedback"

elif "feedback_text" in df.columns:
    feedback_column = "feedback_text"

else:
    raise ValueError(
        "Dataset must contain feedback or feedback_text column"
    )

required_columns = [
    feedback_column,
    "sentiment",
    "complaint_type",
    "priority"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(
            f"Missing required column: {col}"
        )

df = df[required_columns].copy()

df = df.dropna(
    subset=required_columns
)

df[feedback_column] = (
    df[feedback_column].astype(str).str.strip()
)

for col in [
    "sentiment",
    "complaint_type",
    "priority"
]:
    df[col] = df[col].astype(str).str.strip()

df = df[
    df[feedback_column] != ""
].copy()

print("\nClean Dataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())


# ============================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Feedback Records:")
print(df.duplicated(subset=[feedback_column]).sum())


# ------------------------------------------------------------
# 4.1 SENTIMENT DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="sentiment",
    order=df["sentiment"].value_counts().index
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("EDA/sentiment_distribution.png")

plt.close()


# ------------------------------------------------------------
# 4.2 COMPLAINT TYPE DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

sns.countplot(
    data=df,
    y="complaint_type",
    order=df["complaint_type"].value_counts().index
)

plt.title("Complaint Type Distribution")
plt.xlabel("Count")
plt.ylabel("Complaint Type")

plt.tight_layout()

plt.savefig("EDA/complaint_distribution.png")

plt.close()


# ------------------------------------------------------------
# 4.3 PRIORITY DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="priority",
    order=df["priority"].value_counts().index
)

plt.title("Priority Distribution")
plt.xlabel("Priority")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("EDA/priority_distribution.png")

plt.close()


# ------------------------------------------------------------
# 4.4 FEEDBACK LENGTH ANALYSIS
# ------------------------------------------------------------

df["feedback_length"] = (
    df[feedback_column].apply(
        lambda x: len(x.split())
    )
)

plt.figure(figsize=(9, 5))

sns.histplot(
    df["feedback_length"],
    bins=30,
    kde=True
)

plt.title("Feedback Length Distribution")

plt.xlabel("Number of Words")

plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("EDA/feedback_length.png")

plt.close()


# ------------------------------------------------------------
# 4.5 CORRELATION ANALYSIS
# ------------------------------------------------------------

plt.figure(figsize=(7, 5))

correlation = df[
    ["feedback_length"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Feedback Length Correlation")

plt.tight_layout()

plt.savefig("EDA/correlation.png")

plt.close()


print("\nEDA Completed!")
print("EDA Graphs Saved in EDA Folder")


# ============================================================
# 5. DUPLICATE ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

print(
    "Total Records:",
    len(df)
)

print(
    "Unique Feedback:",
    df[feedback_column].nunique()
)

print("\nSentiment Consistency:")

print(
    df.groupby(feedback_column)["sentiment"]
    .nunique()
    .value_counts()
)

print("\nComplaint Consistency:")

print(
    df.groupby(feedback_column)["complaint_type"]
    .nunique()
    .value_counts()
)

print("\nPriority Consistency:")

print(
    df.groupby(feedback_column)["priority"]
    .nunique()
    .value_counts()
)


# ============================================================
# 6. PRIORITY MAJORITY VOTING
# ============================================================

print("\nApplying Priority Majority Voting...")

priority_counts = (

    df.groupby(
        [feedback_column, "priority"]
    )

    .size()

    .reset_index(name="count")

)

priority_majority = (

    priority_counts

    .sort_values(
        [
            feedback_column,
            "count",
            "priority"
        ],

        ascending=[
            True,
            False,
            True
        ]
    )

    .drop_duplicates(
        subset=[feedback_column]
    )

)

priority_mapping = dict(

    zip(
        priority_majority[feedback_column],
        priority_majority["priority"]
    )

)


# Keep one row per unique feedback

df = df.drop_duplicates(
    subset=[feedback_column]
).copy()


# Apply majority priority

df["priority"] = (
    df[feedback_column].map(priority_mapping)
)


df = df.reset_index(drop=True)


print("\nCleaned Dataset Shape:", df.shape)

print("\nPriority Distribution After Voting:")

print(
    df["priority"].value_counts()
)


# Save cleaned dataset

df.to_csv(
    "models/cleaned_dataset.csv",
    index=False
)


# ============================================================
# 7. NLP TEXT PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("NLP TEXT PREPROCESSING")
print("=" * 60)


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


df["cleaned_feedback"] = (
    df[feedback_column].apply(preprocess_text)
)

# Remove empty cleaned text

df = df[
    df["cleaned_feedback"].str.strip() != ""
].copy()

df = df.reset_index(drop=True)

print("\nNLP Preprocessing Completed!")

print("\nOriginal Feedback:")

print(df[feedback_column].iloc[0])

print("\nCleaned Feedback:")

print(df["cleaned_feedback"].iloc[0])


# ============================================================
# 8. INPUT AND TARGET VARIABLES
# ============================================================

X = df["cleaned_feedback"]

y_sentiment = df["sentiment"]

y_complaint = df["complaint_type"]

y_priority = df["priority"]


# ============================================================
# 9. LABEL ENCODING
# ============================================================

sentiment_encoder = LabelEncoder()

complaint_encoder = LabelEncoder()

priority_encoder = LabelEncoder()


ys = sentiment_encoder.fit_transform(
    y_sentiment
)

yc = complaint_encoder.fit_transform(
    y_complaint
)

yp = priority_encoder.fit_transform(
    y_priority
)


print("\nSentiment Classes:")
print(sentiment_encoder.classes_)

print("\nComplaint Classes:")
print(complaint_encoder.classes_)

print("\nPriority Classes:")
print(priority_encoder.classes_)


# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)


X_train, X_test, ys_train, ys_test, yc_train, yc_test, yp_train, yp_test = train_test_split(

    X,
    ys,
    yc,
    yp,

    test_size=0.20,

    random_state=42,

    stratify=ys

)


# Internal validation split

X_fit, X_val, ys_fit, ys_val, yc_fit, yc_val, yp_fit, yp_val = train_test_split(

    X_train,
    ys_train,
    yc_train,
    yp_train,

    test_size=0.15,

    random_state=42,

    stratify=ys_train

)


print("\nTraining Records:", len(X_fit))

print("Validation Records:", len(X_val))

print("Testing Records:", len(X_test))


# ============================================================
# 11. TEXT VECTORIZATION
# ============================================================

print("\n" + "=" * 60)
print("TEXT VECTORIZATION")
print("=" * 60)


MAX_TOKENS = 15000

SEQUENCE_LENGTH = 150

EMBEDDING_DIM = 128


text_vectorizer = TextVectorization(

    max_tokens=MAX_TOKENS,

    output_mode="int",

    output_sequence_length=SEQUENCE_LENGTH

)


# Adapt on training text only

text_vectorizer.adapt(

    tf.data.Dataset.from_tensor_slices(
        X_fit.astype(str).to_numpy()
    ).batch(256)

)


vocab_size = text_vectorizer.vocabulary_size()

print("\nVocabulary Size:", vocab_size)


# Convert to TensorFlow String Tensors

def convert_to_tensor(series):

    return tf.constant(

        series.astype(str)
        .to_numpy()
        .reshape(-1, 1),

        dtype=tf.string

    )


X_fit_tf = convert_to_tensor(X_fit)

X_val_tf = convert_to_tensor(X_val)

X_test_tf = convert_to_tensor(X_test)


# ============================================================
# 12. ANN MODEL ARCHITECTURE
# ============================================================

print("\n" + "=" * 60)
print("ANN MODEL ARCHITECTURE")
print("=" * 60)


text_input = Input(

    shape=(1,),

    dtype=tf.string,

    name="feedback_text"

)


# Text Vectorization

x = text_vectorizer(text_input)


# Embedding Layer

x = Embedding(

    input_dim=vocab_size,

    output_dim=EMBEDDING_DIM,

    mask_zero=True

)(x)


# Global Average Pooling

x = GlobalAveragePooling1D()(x)


# Hidden Layer 1

x = Dense(

    128,

    activation="relu"

)(x)

x = Dropout(0.40)(x)


# Hidden Layer 2

x = Dense(

    64,

    activation="relu"

)(x)

x = Dropout(0.30)(x)


# Hidden Layer 3

x = Dense(

    32,

    activation="relu"

)(x)


# ============================================================
# 13. THREE OUTPUT LAYERS
# ============================================================


sentiment_output = Dense(

    len(sentiment_encoder.classes_),

    activation="softmax",

    name="sentiment"

)(x)


complaint_output = Dense(

    len(complaint_encoder.classes_),

    activation="softmax",

    name="complaint_type"

)(x)


priority_output = Dense(

    len(priority_encoder.classes_),

    activation="softmax",

    name="priority"

)(x)


# Create Model

model = Model(

    inputs=text_input,

    outputs=[

        sentiment_output,

        complaint_output,

        priority_output

    ]

)


model.summary()


# ============================================================
# 14. CLASS WEIGHTING
# ============================================================

print("\n" + "=" * 60)
print("CLASS WEIGHTING")
print("=" * 60)


def calculate_class_weights(y):

    classes = np.unique(y)

    weights = compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y

    )

    return dict(
        zip(classes, weights)
    )


sentiment_weights = calculate_class_weights(
    ys_fit
)

complaint_weights = calculate_class_weights(
    yc_fit
)

priority_weights = calculate_class_weights(
    yp_fit
)


print("\nSentiment Weights:")
print(sentiment_weights)

print("\nComplaint Weights:")
print(complaint_weights)

print("\nPriority Weights:")
print(priority_weights)


# Create sample weights

sentiment_sample_weights = np.array([

    sentiment_weights[label]

    for label in ys_fit

])


complaint_sample_weights = np.array([

    complaint_weights[label]

    for label in yc_fit

])


priority_sample_weights = np.array([

    priority_weights[label]

    for label in yp_fit

])


# ============================================================
# 15. MODEL COMPILATION
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=0.001

    ),

    loss={

        "sentiment":
        tf.keras.losses.SparseCategoricalCrossentropy(),

        "complaint_type":
        tf.keras.losses.SparseCategoricalCrossentropy(),

        "priority":
        tf.keras.losses.SparseCategoricalCrossentropy()

    },

    metrics={

        "sentiment": ["accuracy"],

        "complaint_type": ["accuracy"],

        "priority": ["accuracy"]

    }

)


print("\nANN Model Compiled Successfully!")


# ============================================================
# 16. MACRO F1 CALLBACK
# ============================================================

class MacroF1Callback(Callback):

    def __init__(self, x_val, ys_val, yc_val, yp_val):

        super().__init__()

        self.x_val = x_val

        self.ys_val = ys_val

        self.yc_val = yc_val

        self.yp_val = yp_val

        self.best_f1 = -1

        self.patience = 8

        self.wait = 0

        self.best_weights = None


    def on_epoch_end(self, epoch, logs=None):

        logs = logs if logs is not None else {}

        predictions = self.model.predict(

            self.x_val,

            verbose=0

        )


        sentiment_pred = np.argmax(
            predictions[0],
            axis=1
        )

        complaint_pred = np.argmax(
            predictions[1],
            axis=1
        )

        priority_pred = np.argmax(
            predictions[2],
            axis=1
        )


        sentiment_f1 = f1_score(

            self.ys_val,

            sentiment_pred,

            average="macro",

            zero_division=0

        )


        complaint_f1 = f1_score(

            self.yc_val,

            complaint_pred,

            average="macro",

            zero_division=0

        )


        priority_f1 = f1_score(

            self.yp_val,

            priority_pred,

            average="macro",

            zero_division=0

        )


        overall_f1 = np.mean([

            sentiment_f1,

            complaint_f1,

            priority_f1

        ])


        logs["val_macro_f1"] = overall_f1


        print("\nValidation Macro F1:")

        print(
            f"Sentiment: {sentiment_f1:.4f}"
        )

        print(
            f"Complaint: {complaint_f1:.4f}"
        )

        print(
            f"Priority: {priority_f1:.4f}"
        )

        print(
            f"Overall: {overall_f1:.4f}"
        )


        if overall_f1 > self.best_f1:

            self.best_f1 = overall_f1

            self.best_weights = (
                self.model.get_weights()
            )

            self.wait = 0

        else:

            self.wait += 1


        if self.wait >= self.patience:

            print(
                "\nMacro F1 Early Stopping Triggered!"
            )

            self.model.stop_training = True


    def on_train_end(self, logs=None):

        if self.best_weights is not None:

            self.model.set_weights(
                self.best_weights
            )

            print(
                "\nBest Macro F1 Weights Restored!"
            )


# ============================================================
# 17. CALLBACKS
# ============================================================

macro_f1_callback = MacroF1Callback(

    X_val_tf,

    ys_val,

    yc_val,

    yp_val

)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=0.000001,

    verbose=1

)


# ============================================================
# 18. ANN MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)

# ==========================================
# ANN MODEL TRAINING - FIXED
# ==========================================

print("\nANN MODEL TRAINING STARTED")

history = model.fit(

    X_fit_tf,

    [
        ys_fit,
        yc_fit,
        yp_fit
    ],

    sample_weight=[
        sentiment_sample_weights,
        complaint_sample_weights,
        priority_sample_weights
    ],

    validation_data=(

        X_val_tf,

        [
            ys_val,
            yc_val,
            yp_val
        ]

    ),

    epochs=50,

    batch_size=32,

    callbacks=[
        macro_f1_callback,
        reduce_lr
    ],

    verbose=1

)


# ============================================================
# 19. TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(

    "models/training_history.csv",

    index=False

)


# Accuracy Graph

plt.figure(figsize=(10, 6))

for key in history.history:

    if key.endswith("accuracy"):

        plt.plot(

            history.history[key],

            label=key

        )

plt.title("ANN Training Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    "EDA/training_accuracy.png"
)

plt.close()


# Loss Graph

plt.figure(figsize=(10, 6))

plt.plot(

    history.history["loss"],

    label="Training Loss"

)

plt.plot(

    history.history["val_loss"],

    label="Validation Loss"

)

plt.title("ANN Training Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.tight_layout()

plt.savefig(
    "EDA/training_loss.png"
)

plt.close()


# ============================================================
# 20. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)

print("FINAL MODEL EVALUATION")

print("=" * 60)


results = model.evaluate(

    X_test_tf,

    {

        "sentiment": ys_test,

        "complaint_type": yc_test,

        "priority": yp_test

    },

    verbose=0,

    return_dict=True

)


for metric, value in results.items():

    print(
        f"{metric}: {value:.4f}"
    )


# ============================================================
# 21. PREDICTIONS
# ============================================================

predictions = model.predict(

    X_test_tf,

    verbose=0

)


sentiment_pred = np.argmax(
    predictions[0],
    axis=1
)

complaint_pred = np.argmax(
    predictions[1],
    axis=1
)

priority_pred = np.argmax(
    predictions[2],
    axis=1
)


# ============================================================
# 22. CLASSIFICATION REPORTS
# ============================================================

def evaluate_output(
    name,
    y_true,
    y_pred,
    encoder
):

    print("\n" + "=" * 60)

    print(name.upper(), "REPORT")

    print("=" * 60)


    print(

        classification_report(

            y_true,

            y_pred,

            labels=np.arange(
                len(encoder.classes_)
            ),

            target_names=encoder.classes_,

            zero_division=0

        )

    )


    print(

        "Accuracy:",

        accuracy_score(
            y_true,
            y_pred
        )

    )


    print(

        "Macro F1:",

        f1_score(

            y_true,

            y_pred,

            average="macro",

            zero_division=0

        )

    )


    print("\nActual Distribution:")

    print(
        pd.Series(y_true).value_counts().sort_index()
    )


    print("\nPredicted Distribution:")

    print(
        pd.Series(y_pred).value_counts().sort_index()
    )


    # Confusion Matrix

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=np.arange(
            len(encoder.classes_)
        )

    )


    plt.figure(figsize=(9, 7))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=encoder.classes_,

        yticklabels=encoder.classes_

    )


    plt.title(
        name + " Confusion Matrix"
    )

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        f"EDA/{name}_confusion_matrix.png"
    )

    plt.close()


    return {

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "Macro_F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Weighted_F1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

    }


# Evaluate all outputs

sentiment_results = evaluate_output(

    "Sentiment",

    ys_test,

    sentiment_pred,

    sentiment_encoder

)


complaint_results = evaluate_output(

    "Complaint_Type",

    yc_test,

    complaint_pred,

    complaint_encoder

)


priority_results = evaluate_output(

    "Priority",

    yp_test,

    priority_pred,

    priority_encoder

)


# ============================================================
# 23. SAVE EVALUATION RESULTS
# ============================================================

evaluation_df = pd.DataFrame(

    [

        sentiment_results,

        complaint_results,

        priority_results

    ],

    index=[

        "Sentiment",

        "Complaint Type",

        "Priority"

    ]

)


evaluation_df.to_csv(

    "models/evaluation_results.csv"

)


print("\nFINAL EVALUATION SUMMARY")

print(evaluation_df)


# ============================================================
# 24. SAVE MODEL AND ENCODERS
# ============================================================

model.save(

    "models/feedback_model.keras"

)


joblib.dump(

    sentiment_encoder,

    "models/sentiment_encoder.pkl"

)


joblib.dump(

    complaint_encoder,

    "models/complaint_encoder.pkl"

)


joblib.dump(

    priority_encoder,

    "models/priority_encoder.pkl"

)


# ============================================================
# 25. FINAL COMPLETION
# ============================================================

print("\n" + "=" * 60)

print("CUSTOMER FEEDBACK ANALYZER TRAINING COMPLETED")

print("=" * 60)


print("\nINPUT FEATURE:")
print("Feedback Text Only")


print("\nOUTPUTS:")
print("1. Sentiment")
print("2. Complaint Type")
print("3. Priority")


print("\nSAVED FILES:")

print("models/feedback_model.keras")

print("models/sentiment_encoder.pkl")

print("models/complaint_encoder.pkl")

print("models/priority_encoder.pkl")

print("models/cleaned_dataset.csv")

print("models/training_history.csv")

print("models/evaluation_results.csv")


print("\nEDA GRAPHS SAVED IN EDA FOLDER")

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
