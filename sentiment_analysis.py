import pandas as pd
from textblob import TextBlob

# Read dataset manually to avoid CSV parsing errors
with open("dataset.csv", "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f.readlines() if line.strip()]

# Remove header
texts = lines[1:]

# Create DataFrame
data = pd.DataFrame({"text": texts})

# Sentiment function
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply function
data["Sentiment"] = data["text"].apply(get_sentiment)

# Print and save
print("🧠 Sentiment Analysis Results:\n")
print(data)
data.to_csv("sentiment_results.csv", index=False)
print("\n✅ Results saved to sentiment_results.csv")
