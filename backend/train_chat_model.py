import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Create text dataset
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

moods = [
    "Happy", "Happy", "Happy", "Happy", "Happy", "Happy",
    "Angry", "Angry", "Angry", "Angry", "Angry", "Angry",
    "Relaxed", "Relaxed", "Relaxed", "Relaxed", "Relaxed", "Relaxed",
    "Bored", "Bored", "Bored", "Bored", "Bored", "Bored",
    "Stressed", "Stressed", "Stressed", "Stressed", "Stressed", "Stressed",
    "Excited", "Excited", "Excited", "Excited", "Excited", "Excited",
    "Sad", "Sad", "Sad", "Sad", "Sad", "Sad"
]

# Create DataFrame
data = pd.DataFrame({
    'text': texts,
    'mood': moods
})

# Save dataset
data.to_csv("text_mood_dataset.csv", index=False)
print("Text mood dataset created and saved!")

# Split features and target
X = data['text']
y = data['mood']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create vectorizer and model
vectorizer = CountVectorizer()
model = MultinomialNB()

# Transform text data
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Save model and vectorizer
pickle.dump(model, open("chat_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Chat model and vectorizer saved successfully!")

# Test with sample inputs
test_texts = [
    "I feel stressed and tired from work today",
    "I'm so excited about the weekend!",
    "Feeling bored and need something fun to do",
    "I'm feeling relaxed and peaceful right now",
    "I'm angry about what happened earlier",
    "I'm feeling sad and lonely today"
]

print("\nTesting the model:")
for text in test_texts:
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    print(f"Text: '{text}' -> Predicted Mood: {prediction}")
