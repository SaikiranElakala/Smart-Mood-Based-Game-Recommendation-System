import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import pickle
import numpy as np

# =========================================================
# MODEL 1: Mood Questionnaire Model (Logistic Regression)
# =========================================================
print("=" * 60)
print("  TRAINING MODEL 1: MOOD QUESTIONNAIRE")
print("  Algorithm : Logistic Regression")
print("=" * 60)

data = pd.read_csv("final_questionnaire_dataset.csv")
print(f"[+] Dataset loaded     : {data.shape[0]} rows, {data.shape[1]} columns")
print(f"[+] Features           : {list(data.columns[:-1])}")
print(f"[+] Target             : Final_Mood")

X = data.drop("Final_Mood", axis=1)
y = data["Final_Mood"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"[+] Train samples      : {len(X_train)}")
print(f"[+] Test  samples      : {len(X_test)}")

print("\n[*] Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

cv_scores = cross_val_score(model, X, y, cv=5)

print(f"\n[+] Test Accuracy      : {acc * 100:.2f}%")
print(f"[+] Cross-Val Accuracy : {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
print("\n[+] Classification Report:")
print(classification_report(y_test, y_pred))

pickle.dump(model, open("model.pkl", "wb"))
print("[✓] model.pkl saved!\n")


# =========================================================
# MODEL 2: Chat Text Mood Model (Naive Bayes + TF-IDF)
# =========================================================
print("=" * 60)
print("  TRAINING MODEL 2: CHAT TEXT MOOD")
print("  Algorithm : Naive Bayes + TF-IDF Vectorizer")
print("=" * 60)

# Expanded dataset - 50 sentences per mood class (350 total)
texts = [
    # ---- HAPPY (50) ----
    "I feel so happy today", "I'm feeling great and excited", "This is the best day ever",
    "I'm so joyful right now", "I'm feeling wonderful and amazing", "I'm happy and cheerful",
    "Life is beautiful and I love it", "I am on top of the world today",
    "Everything is going perfectly well", "I feel so blessed and grateful",
    "I had an amazing day and I loved it", "My heart is full of happiness",
    "I woke up feeling fantastic today", "I can't stop smiling today",
    "I feel so positive and uplifted", "Today is absolutely wonderful",
    "I feel pure joy and contentment", "I'm bursting with happiness",
    "Things could not be better right now", "I'm in a great mood today",
    "I feel so light and carefree", "I had so much fun today",
    "I'm overjoyed about my good news", "I feel elated and delighted",
    "My day has been nothing short of perfect", "I feel so alive and vibrant",
    "I'm really pleased with how things are going", "I feel radiant and full of energy",
    "Every moment today has been a delight", "I'm smiling from ear to ear",
    "I feel so fortunate and happy", "I received wonderful news today",
    "I'm so grateful and happy", "I feel warm and joyful inside",
    "My spirits are incredibly high today", "I feel like dancing with joy",
    "I'm having the time of my life", "I feel incredible and happy",
    "I am so happy with my achievements", "Happiness fills my heart today",
    "I feel so content and at peace", "I woke up feeling wonderful",
    "I feel deeply happy and fulfilled", "Today has been purely joyful",
    "I feel absolutely fantastic", "I'm thrilled with how today went",
    "I feel so much love and happiness", "Today made me incredibly happy",
    "I am truly joyful today", "I feel blissful and happy",

    # ---- ANGRY (50) ----
    "I'm angry and frustrated", "I'm really mad about this", "I feel so irritated and annoyed",
    "I'm furious about what happened", "I'm feeling very angry today", "I'm angry and upset",
    "I am boiling with rage right now", "I can't believe how angry I am",
    "This situation makes me so furious", "I'm incredibly irritated and angry",
    "I feel a burning anger inside me", "I am absolutely livid right now",
    "I'm seething with anger", "I lost my temper today",
    "I am so fed up and angry", "I can't control my anger today",
    "I feel intense rage inside", "Everything is making me angry",
    "I'm so annoyed I can barely think", "I feel deeply wronged and angry",
    "My anger is out of control today", "I'm steaming with frustration",
    "I feel like I might explode from anger", "I am irate about this situation",
    "I have never been this angry before", "I'm so angry I can't speak",
    "I feel aggressive and very angry", "I am outraged by this behavior",
    "This is unacceptable and I'm furious", "I'm seeing red right now",
    "I'm beyond angry at this point", "I feel hostile and angry",
    "My blood is boiling from anger", "I feel intensely angry and resentful",
    "I'm fuming and very upset", "I can't calm down I'm so angry",
    "I feel aggressive and irritated", "I'm disgusted and furious",
    "I feel betrayed and very angry", "I'm enraged by this injustice",
    "I hate this situation so much", "I'm overwhelmed with anger",
    "I feel provoked and ready to explode", "I'm infuriated by this",
    "I feel rage building inside me", "I'm violently upset about this",
    "I feel so disrespected and angry", "I'm cross and irritated",
    "I'm mad and I can't hide it", "I feel wrathful and angry today",

    # ---- RELAXED (50) ----
    "I'm feeling relaxed and calm", "I feel so peaceful right now", "I'm very relaxed and comfortable",
    "I'm feeling tranquil and serene", "I'm calm and at ease today", "I'm relaxed and peaceful",
    "I feel a deep sense of calm", "I am completely at ease today",
    "I feel so settled and relaxed", "I feel perfectly composed and calm",
    "I am utterly relaxed and content", "I feel a wonderful sense of serenity",
    "I'm feeling cool calm and collected", "I feel so rested and at peace",
    "I have a quiet mind and relaxed body", "I feel gentle and easygoing today",
    "Everything feels smooth and relaxed", "I'm chilling and feeling great",
    "I feel no tension at all today", "I'm lounging and feeling peaceful",
    "I feel slow and mellow in a good way", "I'm completely free of stress",
    "I feel light and unhurried today", "I'm in a calm and restful state",
    "I feel so grounded and peaceful", "I am enjoying a gentle peaceful day",
    "I feel like I'm floating on air peacefully", "I'm totally unwound and relaxed",
    "Everything around me feels quiet and calm", "I feel zero anxiety today",
    "I'm at perfect peace with myself", "I feel comfortably numb and relaxed",
    "I'm happily doing nothing and feeling fine", "I feel so harmonious and balanced",
    "I feel serenely calm and stress-free", "I'm breathing easily and feeling relaxed",
    "I feel so soft and unhurried today", "I'm in my happy relaxed place",
    "I feel incredibly peaceful inside", "I am radiating calm and ease",
    "I feel quieted and fully relaxed", "I'm free of worries and feeling calm",
    "I feel centered and at rest", "I'm peaceful and unbothered today",
    "I feel like everything is fine and calm", "I have a relaxed and easy vibe",
    "I'm chilled out and feeling great", "I feel perfectly calm and focused",
    "I'm at ease with the world today", "I feel deeply rested and peaceful",

    # ---- BORED (50) ----
    "I'm feeling bored and uninterested", "I'm so bored and have nothing to do", "I feel restless and bored",
    "I'm feeling dull and uninterested", "I'm bored and need some excitement", "I'm bored and tired",
    "There is absolutely nothing to do today", "I feel so uninspired and bored",
    "I'm dragging through the day with boredom", "I feel like time is standing still",
    "Everything feels dull and boring to me", "I'm looking for something interesting to do",
    "I feel like I'm wasting time today", "I can't find anything fun to do",
    "I'm so bored I don't know what to do", "I feel incredibly understimulated",
    "I feel restless and have no motivation", "I'm bored out of my mind",
    "I feel like doing nothing and everything bores me", "I'm just going through the motions",
    "I feel disconnected and bored today", "I need some excitement in my life",
    "I feel sluggish and completely bored", "I'm zoning out from boredom",
    "I feel lifeless and uninterested today", "I'm staring at walls from boredom",
    "I can't get engaged in anything today", "I feel so monotonous and bored",
    "I feel like every day is the same boring routine", "I'm yawning from boredom",
    "I have zero enthusiasm right now", "I feel so flat and unexcited",
    "I'm just existing today with no interest", "I feel jaded and completely bored",
    "Nothing interests me today at all", "I'm shuffling through the day bored",
    "I feel idle and completely purposeless", "I'm wasting the day being bored",
    "I feel numb from boredom today", "I can't shake this boring feeling",
    "I feel passive and entirely uninterested", "I'm bored and scrolling endlessly",
    "I feel no drive or interest today", "I'm going crazy from the boredom",
    "I feel stagnant and deeply bored", "I have nothing stimulating to do",
    "I feel hollow and unengaged today", "I'm utterly bored and restless",
    "I feel disengaged and very bored", "I'm waiting for something interesting to happen",

    # ---- STRESSED (50) ----
    "I'm feeling stressed and overwhelmed", "I feel so stressed from work", "I'm anxious and stressed out",
    "I'm feeling very pressured and stressed", "I'm overwhelmed with stress today", "I'm stressed and tired",
    "I have too much on my plate right now", "I can't handle all this pressure",
    "I feel crushed under the weight of stress", "I'm barely holding it together",
    "I feel like I'm about to break down", "My mind is spinning from stress",
    "I can't stop worrying about everything", "I'm exhausted from all this stress",
    "I feel tense and very wound up", "I'm stressed to the point of breakdown",
    "I feel panicked and overwhelmed today", "My chest feels tight from stress",
    "I feel like I have no control today", "I'm stretched way too thin",
    "I can't focus because I'm so stressed", "I feel emotionally and mentally drained",
    "I'm running on empty from stress", "I feel pressure from every direction",
    "Everything is piling up and I'm stressed", "I feel like I'm drowning in tasks",
    "I can't slow my racing thoughts down", "I feel constantly on edge",
    "I'm stressed and can't relax at all", "I feel like there are not enough hours",
    "I feel overwhelmed by responsibilities", "I can't breathe from all this stress",
    "I feel frazzled and extremely stressed", "I'm at my wits end with stress",
    "I feel tightly wound and about to snap", "I feel overwhelmed with deadlines",
    "I have so much to do and no time", "I feel burned out and very stressed",
    "I'm consumed by worry and stress", "I feel mentally exhausted from stress",
    "I feel trapped by my responsibilities", "I'm anxious and cannot calm down",
    "I feel completely overwhelmed today", "I'm under too much pressure right now",
    "I feel tense and restless from stress", "I'm hyper anxious and stressed",
    "I feel like I'm on the edge today", "I'm stressed about everything at once",
    "I feel so much pressure I could cry", "I'm overwhelmed and need a break",

    # ---- EXCITED (50) ----
    "I'm so excited about this", "I'm feeling thrilled and excited", "I'm really excited and happy",
    "I'm feeling enthusiastic and excited", "I'm excited and can't wait", "I'm excited and ready",
    "I'm buzzing with excitement today", "I cannot contain my excitement",
    "I feel absolutely electrified right now", "I'm over the moon with excitement",
    "I feel like a kid on Christmas morning", "I'm vibrating with pure excitement",
    "I feel pumped up and ready to go", "I'm counting down with excitement",
    "I can barely sit still I'm so excited", "I feel an electric energy today",
    "I'm fired up and full of excitement", "I'm anticipating something amazing",
    "I feel high energy and super excited", "I feel like anything is possible today",
    "I'm hyped up and ready to go", "I feel so stoked right now",
    "I'm thrilled and full of energy", "I feel giddy with excitement",
    "I'm so eager and excited today", "I feel exhilarated and alive",
    "I'm jumping with excitement inside", "I feel an incredible surge of energy",
    "I'm very psyched about what's coming", "I feel amazed and deeply excited",
    "I'm filled with anticipation and excitement", "I feel amped and ready",
    "I'm beside myself with excitement", "I feel a rush of excitement right now",
    "I'm enthusiastic about today", "I feel passion and excitement",
    "I can't wait for what's ahead", "I feel charged with excitement",
    "I'm so excited I could burst", "I feel wide awake and super excited",
    "I'm overflowing with positive energy", "I feel exhilarated by the possibilities",
    "I'm passionate and really excited", "I feel thrilled about my plans",
    "I'm eagerly waiting with excitement", "I feel so much enthusiasm today",
    "I'm wildly excited about this opportunity", "I feel bright and buzzing",
    "I'm excited about the possibilities today", "I feel alive with excitement",

    # ---- SAD (50) ----
    "I'm feeling sad and depressed", "I feel so sad and lonely", "I'm feeling down and sad",
    "I'm sad and unhappy today", "I'm feeling very sad right now", "I'm sad and miserable",
    "I feel an emptiness I can't explain", "I feel deeply saddened today",
    "I'm heartbroken and very sad", "I feel like crying for no reason",
    "I feel a heavy sadness inside me", "I'm mourning and feeling really low",
    "I feel lost and very sad today", "I feel a deep ache in my heart",
    "I'm struggling to feel happy today", "I feel gloomy and very down",
    "I feel like nothing matters today", "I'm crying inside even if not outside",
    "I feel hopeless and very sad", "I feel like the world is against me",
    "I'm hurting deeply inside today", "I feel numb and incredibly sad",
    "I feel a profound sadness today", "I'm grieving and feeling very sad",
    "I feel so alone and deeply sad", "I feel like I have no energy from sadness",
    "I feel defeated and deeply sad", "I'm broken hearted today",
    "I feel melancholy and very low", "I feel like I cannot go on",
    "I feel despair and deep sadness", "I'm consumed by sadness today",
    "I feel so sorrowful right now", "I feel forlorn and deeply sad",
    "I can't shake this sadness away", "I feel crushed and very sad",
    "I feel like weeping all the time", "I'm feeling very blue today",
    "I feel so down and out today", "I feel heartache and deep sadness",
    "I feel so miserable and low", "I'm struggling through sadness",
    "I feel like I have lost everything", "I feel teary and deeply sad",
    "I'm carrying a weight of sadness", "I feel downcast and hopeless",
    "I feel tremendous sadness inside", "I'm overwhelmed by grief and sadness",
    "I feel dark and very sad today", "I feel profoundly sorrowful today",
]

moods = (
    ["Happy"] * 50 + ["Angry"] * 50 + ["Relaxed"] * 50 +
    ["Bored"] * 50 + ["Stressed"] * 50 + ["Excited"] * 50 + ["Sad"] * 50
)

data2 = pd.DataFrame({"text": texts, "mood": moods})
data2.to_csv("text_mood_dataset.csv", index=False)
print(f"[+] Dataset created    : {len(data2)} samples (50 per mood class)")
print(f"[+] Classes            : {sorted(data2['mood'].unique())}")

X2 = data2["text"]
y2 = data2["mood"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)
print(f"[+] Train samples      : {len(X2_train)}")
print(f"[+] Test  samples      : {len(X2_test)}")

print("\n[*] Training model with TF-IDF + Naive Bayes...")
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
chat_model = MultinomialNB(alpha=0.5)

X2_train_vec = vectorizer.fit_transform(X2_train)
X2_test_vec = vectorizer.transform(X2_test)

chat_model.fit(X2_train_vec, y2_train)
y2_pred = chat_model.predict(X2_test_vec)
acc2 = accuracy_score(y2_test, y2_pred)

cv2 = cross_val_score(
    MultinomialNB(alpha=0.5),
    vectorizer.fit_transform(X2), y2, cv=5
)

print(f"\n[+] Test Accuracy      : {acc2 * 100:.2f}%")
print(f"[+] Cross-Val Accuracy : {cv2.mean() * 100:.2f}% (+/- {cv2.std() * 100:.2f}%)")
print("\n[+] Classification Report:")
print(classification_report(y2_test, y2_pred))

pickle.dump(chat_model, open("chat_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("[✓] chat_model.pkl saved!")
print("[✓] vectorizer.pkl saved!\n")

# ---- Live test predictions ----
print("=" * 60)
print("  LIVE PREDICTION TEST")
print("=" * 60)
test_sentences = [
    "I feel stressed and tired from work today",
    "I'm so excited about the weekend!",
    "Feeling bored and need something fun to do",
    "I'm feeling relaxed and peaceful right now",
    "I'm angry about what happened earlier",
    "I'm feeling sad and lonely today",
    "I am so happy today everything is great",
    "I feel furious and upset right now",
]

vectorizer2 = pickle.load(open("vectorizer.pkl", "rb"))
chat_model2 = pickle.load(open("chat_model.pkl", "rb"))

for sentence in test_sentences:
    vec = vectorizer2.transform([sentence])
    pred = chat_model2.predict(vec)[0]
    proba = chat_model2.predict_proba(vec)[0]
    confidence = max(proba) * 100
    print(f"  Input     : {sentence}")
    print(f"  Predicted : {pred}  (Confidence: {confidence:.1f}%)\n")

print("=" * 60)
print("  ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("=" * 60)
