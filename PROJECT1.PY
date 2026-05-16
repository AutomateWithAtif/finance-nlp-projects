import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from textblob import TextBlob
import warnings
warnings.filterwarnings("ignore")

headlines = [
    ("Apple reports record-breaking quarterly profits", "positive"),
    ("Company beats earnings estimates by 15 percent", "positive"),
    ("Stock surges after FDA approves new drug", "positive"),
    ("Bank reports massive losses in fourth quarter", "negative"),
    ("Company files for bankruptcy amid debt crisis", "negative"),
    ("CEO resigns following accounting scandal", "negative"),
    ("Company releases annual report for fiscal year", "neutral"),
    ("Federal Reserve holds interest rates steady", "neutral"),
    ("Quarterly earnings call set for Friday morning", "neutral"),
]

df = pd.DataFrame(headlines, columns=["headline", "true_label"])

def predict(text):
    score = TextBlob(text.lower()).sentiment.polarity
    if score > 0.05: return "positive"
    elif score < -0.05: return "negative"
    else: return "neutral"

df["predicted"] = df["headline"].apply(predict)
accuracy = (df["predicted"] == df["true_label"]).mean()

print("=" * 50)
print("HEADLINE MOOD TRACKER — Project 1")
print("=" * 50)
for _, row in df.iterrows():
    tick = "✓" if row["predicted"] == row["true_label"] else "✗"
    print(f"{tick} [{row['predicted'].upper():8}] {row['headline'][:40]}")
print(f"\nAccuracy: {accuracy:.0%}")
print("\nProject 1 complete!")