import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

#Set Visualization style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

#Create folder for graphs
os.makedirs("eda_graphs", exist_ok=True)

#load data
df = pd.read_csv("dataset.csv")

print("Data Loaded Successfully!")
print("\nDataset Shape:",df.shape)

#1. Sentiment Distribution

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="sentiment", hue="sentiment",
              order=df["sentiment"].value_counts().index,
              palette="viridis", legend=False)


plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_graphs/sentiment_distribution.jpeg")
plt.show()

#2. Complaint Type Distribution

plt.figure(figsize=(12, 6))

sns.countplot(data=df, y="complaint_type",
              hue="complaint_type",
              order=df["complaint_type"].value_counts().index,
              palette="magma", legend=False)

plt.title("Complaint Type Distribution")
plt.xlabel("Count")
plt.ylabel("Complaint Type")
plt.tight_layout()
plt.savefig("eda_graphs/complaint_distribution.jpeg")
plt.show()

#3.Priority Distribution

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="priority", hue="priority",order=["Low","Medium","High"], palette="Set2", legend=False)

plt.title("Complaint Priority Distribution")
plt.xlabel("Priority")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_graphs/priority_distribution.jpeg")
plt.show()


#4.Sentiment VS Priority

plt.figure(figsize=(9, 5))

sns.countplot(data=df, x="sentiment", hue="priority",order=["Positive","Negative","Neutral"], hue_order=["Low","Medium","High"], palette="Set1")

plt.title("Sentiment VS Priority")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_graphs/sentiment_vs_priority.jpeg")
plt.show()

#5. complaint type VS Sentiment

plt.figure(figsize=(13, 7))

sns.countplot(data=df, y="complaint_type",
              hue="sentiment",
              palette="Set2")

plt.title("Complaint Type vs Sentiment")
plt.xlabel("Count")
plt.ylabel("Complaint Type")
plt.tight_layout()
plt.savefig("eda_graphs/complaint_vs_sentiment.png")
plt.show()


# FINAL EDA SUMMARY
# =====================================================

print("\n========== EDA SUMMARY ==========")

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nComplaint Type Distribution:")
print(df["complaint_type"].value_counts())

print("\nPriority Distribution:")
print(df["priority"].value_counts())


print("\nAll EDA Graphs Saved in eda_graphs Folder!")

print("\nEDA COMPLETED SUCCESSFULLY!")


