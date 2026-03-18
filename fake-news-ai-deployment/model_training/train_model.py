import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------
# SIMPLE DATA (NO PANDAS)
# -------------------------
texts = [
    "Breaking news market crashes",
    "Celebrity gossip fake news",
    "Government passes new law",
    "Click here to win money",
    "Elections results announced",
    "You won lottery claim now"
]

labels = [1, 0, 1, 0, 1, 0]  # 1 = REAL, 0 = FAKE

# -------------------------
# VECTORIZATION
# -------------------------
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(texts)

# -------------------------
# TRAIN MODEL
# -------------------------
model = LogisticRegression()
model.fit(X_vectorized, labels)

print("✅ Model trained")

# -------------------------
# SAVE MODEL
# -------------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app_path = os.path.join(base_dir, "app")

os.makedirs(app_path, exist_ok=True)

model_path = os.path.join(app_path, "model.pkl")
vectorizer_path = os.path.join(app_path, "vectorizer.pkl")

joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print("✅ Model saved at:", model_path)
print("✅ Vectorizer saved at:", vectorizer_path)