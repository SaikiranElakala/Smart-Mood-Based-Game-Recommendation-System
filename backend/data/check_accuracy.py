import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report
import pickle

# =========================================================
# MODEL 1: Mood Questionnaire Model (LogisticRegression)
# =========================================================
print("=" * 60)
print("  MODEL 1: MOOD QUESTIONNAIRE (Logistic Regression)")
print("=" * 60)

data = pd.read_csv("final_questionnaire_dataset.csv")
print(f"Dataset shape       : {data.shape}")
print(f"Features            : {list(data.columns[:-1])}")
print(f"Target column       : Final_Mood")

mood_counts = data["Final_Mood"].value_counts()
print(f"\nClass distribution:")
for mood, count in mood_counts.items():
    print(f"  {mood:<15} : {count}")

X = data.drop("Final_Mood", axis=1)
y = data["Final_Mood"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining samples    : {len(X_train)}")
print(f"Testing  samples    : {len(X_test)}")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n>>> Accuracy        : {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

pickle.dump(model, open("model.pkl", "wb"))
print("model.pkl saved!\n")

# =========================================================
# MODEL 2: Chat / Text Mood Model (Naive Bayes)
# =========================================================
print("=" * 60)
print("  MODEL 2: CHAT TEXT MOOD (Naive Bayes)")
print("=" * 60)

texts = [
    "I feel so happy today", "I'm feeling great and excited", "This is the best day ever",
    "I'm so joyful right now", "I'm feeling wonderful and amazing", "I'm happy and cheerful",
    "I'm angry and frustrated", "I'm really mad about this", "I feel so irritated and annoyed",
    "I'm furious about what happened", "I'm feeling very angry today", "I'm angry and upset",
    "I'm feeling relaxed and calm", "I feel so peaceful right now", "I'm very relaxed and comfortable",
    "I'm feeling tranquil and serene", "I'm calm and at ease today", "I'm relaxed and peaceful",
    "I'm feeling bored and uninterested", "I'm so bored and have nothing to do", "I feel restless and bored",
    "I'm feeling dull and uninterested", "I'm bored and need some excitement", "I'm bored and tired",
    "I'm feeling stressed and overwhelmed", "I feel so stressed from work", "I'm anxious and stressed out",
    "I'm feeling very pressured and stressed", "I'm overwhelmed with stress today", "I'm stressed and tired",
    "I'm so excited about this", "I'm feeling thrilled and excited", "I'm really excited and happy",
    "I'm feeling enthusiastic and excited", "I'm excited and can't wait", "I'm excited and ready",
    "I'm feeling sad and depressed", "I feel so sad and lonely", "I'm feeling down and sad",
    "I'm sad and unhappy today", "I'm feeling very sad right now", "I'm sad and miserable"
]
moods = (
    ["Happy"] * 6 + ["Angry"] * 6 + ["Relaxed"] * 6 +
    ["Bored"] * 6 + ["Stressed"] * 6 + ["Excited"] * 6 + ["Sad"] * 6
)

data2 = pd.DataFrame({"text": texts, "mood": moods})
print(f"Dataset size        : {len(data2)} samples")
print(f"Classes             : {sorted(data2['mood'].unique())}")

X2 = data2["text"]
y2 = data2["mood"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)
print(f"Training samples    : {len(X2_train)}")
print(f"Testing  samples    : {len(X2_test)}")

vectorizer = CountVectorizer()
chat_model = MultinomialNB()
X2_train_vec = vectorizer.fit_transform(X2_train)
X2_test_vec = vectorizer.transform(X2_test)

chat_model.fit(X2_train_vec, y2_train)
y2_pred = chat_model.predict(X2_test_vec)
accuracy2 = accuracy_score(y2_test, y2_pred)
print(f"\n>>> Accuracy        : {accuracy2 * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y2_test, y2_pred))

pickle.dump(chat_model, open("chat_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("chat_model.pkl and vectorizer.pkl saved!")

# Live test
print("\n--- Live Prediction Test ---")
test_sentences = [
    "I feel stressed and tired from work today",
    "I'm so excited about the weekend!",
    "Feeling bored and need something fun to do",
    "I'm feeling relaxed and peaceful right now",
    "I'm angry about what happened earlier",
    "I'm feeling sad and lonely today"
]
for sentence in test_sentences:
    vec = vectorizer.transform([sentence])
    pred = chat_model.predict(vec)[0]
    print(f"  '{sentence}'")
    print(f"  -> Predicted Mood: {pred}\n")
