import pandas as pd
import pickle
import json
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_evaluate():
    print("Loading synthetic dataset...")
    df = pd.read_csv("synthetic_dataset.csv")
    
    # 2. Prepare Input Data
    # Combine job description and resume text
    df["text"] = df["Job_Description"] + " " + df["Resume_Text"]
    X_text = df["text"]
    y = df["Label"]
    
    # 3. Convert Text to Features
    print("Loading BERT model and generating embeddings... (This may take a minute)")
    model_emb = SentenceTransformer('all-mpnet-base-v2')
    X = model_emb.encode(X_text.tolist())
    
    # 4. Train ML Model
    print("Training Logistic Regression model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # 5. Evaluate Model
    print("Evaluating model...")
    pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred).tolist()
    report = classification_report(y_test, pred, output_dict=True)
    
    print(f"Accuracy: {acc}")
    print("Classification Report:")
    print(classification_report(y_test, pred))
    
    # 6. Save Model & Metrics
    print("Saving model to 'model.pkl'...")
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    print("Saving metrics to 'metrics.json'...")
    metrics = {
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("Training complete! Artifacts saved.")

if __name__ == "__main__":
    train_and_evaluate()
