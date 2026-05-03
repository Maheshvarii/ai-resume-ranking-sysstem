import os
import streamlit as st
import nltk
import PyPDF2
import pandas as pd
import spacy
import pickle
import json
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
import plotly.express as px

# ----------------- Configuration & Setup -----------------
st.set_page_config(page_title="AI Resume Ranking System", page_icon="📄", layout="wide")

@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')

download_nltk_data()
stop_words = set(stopwords.words('english'))

@st.cache_resource
def load_spacy_model():
    return spacy.load("en_core_web_sm")

nlp = load_spacy_model()

@st.cache_resource
def load_bert_model():
    return SentenceTransformer('all-mpnet-base-v2')

bert_model = load_bert_model()

@st.cache_resource
def load_trained_model():
    try:
        with open("model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

trained_model = load_trained_model()

@st.cache_resource
def load_metrics():
    try:
        with open("metrics.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None

metrics = load_metrics()

# ----------------- Helper Functions -----------------
def extract_text_from_pdf(file_obj):
    text = ""
    reader = PyPDF2.PdfReader(file_obj)
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text

def extract_text_from_txt(file_obj):
    return file_obj.read().decode("utf-8", errors="ignore")

def preprocess(text):
    words = text.lower().split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def extract_skills_ner(text):
    """
    Uses Spacy NER to extract potential skills.
    Extracts Proper Nouns and standard Nouns, removing common stop words.
    """
    doc = nlp(text)
    skills = set()
    for token in doc:
        if token.pos_ in ["PROPN", "NOUN"] and not token.is_stop and len(token.text) > 2:
            skills.add(token.text.lower())
    return skills

def calculate_tfidf_score(job_desc_prep, resumes_prep):
    vectorizer = TfidfVectorizer()
    resume_vectors = vectorizer.fit_transform(resumes_prep)
    job_vector = vectorizer.transform([job_desc_prep])
    scores = cosine_similarity(job_vector, resume_vectors)[0]
    return [float(s) for s in scores]

def calculate_bert_score(job_desc, resumes):
    resume_embeddings = bert_model.encode(resumes)
    job_embedding = bert_model.encode(job_desc)
    scores = util.cos_sim(job_embedding, resume_embeddings)[0]
    return [float(s) for s in scores]

def get_status_color(score):
    if score >= 0.8:
        return "🟢 High"
    elif score >= 0.5:
        return "🟡 Medium"
    else:
        return "🔴 Low"

# ----------------- UI Styling -----------------
st.markdown("""
<style>
    /* Premium Dashboard Styling */
    .stApp {
        background: #F8F9FA;
        color: #212529;
    }
    .main-header {
        text-align: center;
        background: linear-gradient(90deg, #1E3A8A, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        margin-bottom: 0px;
    }
    .sub-header {
        text-align: center;
        color: #6C757D;
        margin-bottom: 30px;
    }
    div[data-testid="metric-container"] {
        background-color: white;
        border: 1px solid #E9ECEF;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
    }
    .badge-match {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 14px;
        font-weight: bold;
        margin: 2px;
        display: inline-block;
    }
    .badge-missing {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 14px;
        font-weight: bold;
        margin: 2px;
        display: inline-block;
    }
    .stButton>button {
        background: linear-gradient(90deg, #3B82F6, #60A5FA);
        color: white;
        font-weight: bold;
        border-radius: 8px;
        width: 100%;
        padding: 10px;
    }
    .footer {
        text-align: center;
        margin-top: 50px;
        padding-top: 20px;
        border-top: 1px solid #E9ECEF;
        color: #6C757D;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- 1. Header -----------------
st.markdown("<h1 class='main-header'>AI Resume Ranking System</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>A Professional ML Dashboard for Candidate Selection</p>", unsafe_allow_html=True)

# ----------------- 2. Upload Section -----------------
st.markdown("### 📂 Input Panel")
col1, col2 = st.columns([1, 1])

with col1:
    uploaded_files = st.file_uploader("Upload Resumes (Multiple PDFs/TXTs)", type=['pdf', 'txt'], accept_multiple_files=True)

with col2:
    job_desc = st.text_area("📝 Job Description", height=150, placeholder="Enter job description containing required skills...")
    
model_choice = st.radio("⚙️ Model Selection", ["BERT (Recommended)", "TF-IDF"], horizontal=True)

analyze_btn = st.button("🚀 Analyze Candidates")

if analyze_btn:
    if not uploaded_files:
        st.error("Please upload at least one resume.")
        st.stop()
    if not job_desc:
        st.error("Please enter a job description.")
        st.stop()

    with st.spinner("Processing Resumes and Running ML Models..."):
        resumes = []
        filenames = []
        for file in uploaded_files:
            if file.name.endswith('.pdf'):
                resumes.append(extract_text_from_pdf(file))
            elif file.name.endswith('.txt'):
                resumes.append(extract_text_from_txt(file))
            filenames.append(file.name)

        job_desc_prep = preprocess(job_desc)
        resumes_prep = [preprocess(r) for r in resumes]

        # Get Scores for BOTH models for the comparison table
        bert_scores = calculate_bert_score(job_desc, resumes)
        tfidf_scores = calculate_tfidf_score(job_desc_prep, resumes_prep)
        
        # Select active score based on user choice
        active_scores = bert_scores if "BERT" in model_choice else tfidf_scores
        
        # Rank the candidates based on active score
        ranked_indices = sorted(range(len(active_scores)), key=lambda i: active_scores[i], reverse=True)
        
        # Data aggregation
        results = []
        for i in ranked_indices:
            score = active_scores[i]
            
            # NER skill extraction
            job_skills = extract_skills_ner(job_desc)
            resume_skills = extract_skills_ner(resumes[i])
            
            # Missing skills = Job skills - Resume skills
            missing_skills = job_skills - resume_skills
            matched_skills = job_skills.intersection(resume_skills)
            
            match_percentage = (len(matched_skills) / len(job_skills) * 100) if len(job_skills) > 0 else 100

            # ML Prediction using trained Logistic Regression
            if trained_model:
                combined_text = job_desc + " " + resumes[i]
                combined_vec = bert_model.encode([combined_text])
                ml_pred = trained_model.predict(combined_vec)[0]
                ml_label = "✅ Match" if ml_pred == 1 else "❌ No Match"
            else:
                ml_label = "N/A"

            results.append({
                "Rank": len(results) + 1,
                "Candidate": filenames[i],
                "Score": round(score * 100, 2),
                "Status": get_status_color(score),
                "ML Prediction": ml_label,
                "Match Percentage": match_percentage,
                "Matched Skills": list(matched_skills),
                "Missing Skills": list(missing_skills),
                "Resume Text": resumes[i],
                "BERT Score": round(bert_scores[i] * 100, 2),
                "TF-IDF Score": round(tfidf_scores[i] * 100, 2)
            })
            
        df_results = pd.DataFrame(results)
        
        st.divider()

        # ----------------- 3. Summary Cards -----------------
        st.markdown("### 📊 Quick Insights")
        c1, c2, c3, c4 = st.columns(4)
        top_candidate = df_results.iloc[0]
        c1.metric("Total Resumes", len(resumes))
        c2.metric("Top Score", f"{top_candidate['Score']}%")
        c3.metric("Average Score", f"{round(df_results['Score'].mean(), 2)}%")
        c4.metric("Selected Candidate", top_candidate['Candidate'])
        
        st.divider()

        # ----------------- 4. Ranking Table -----------------
        st.markdown("### 🏆 Ranking Table")
        st.dataframe(
            df_results[["Rank", "Candidate", "Score", "Status", "ML Prediction"]].style.map(
                lambda v: 'color: green' if 'High' in str(v) else ('color: orange' if 'Medium' in str(v) else 'color: red'), 
                subset=['Status']
            ),
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        
        # ----------------- 5 & 6. Details Panel & Graphs -----------------
        st.markdown("### 🧠 Candidate Detail & Analytics")
        
        selected_candidate_name = st.selectbox("Select Candidate for Details", df_results["Candidate"].tolist())
        selected_data = df_results[df_results["Candidate"] == selected_candidate_name].iloc[0]
        
        col_detail, col_charts = st.columns([1.5, 1])
        
        with col_detail:
            st.markdown(f"**Match Score:** {selected_data['Score']}%")
            
            st.markdown("**Matched Skills:**")
            if selected_data['Matched Skills']:
                badges = "".join([f"<span class='badge-match'>✔️ {skill}</span>" for skill in selected_data['Matched Skills']])
                st.markdown(badges, unsafe_allow_html=True)
            else:
                st.info("No explicit matched skills found.")
                
            st.markdown("**Missing Skills:**")
            if selected_data['Missing Skills']:
                badges = "".join([f"<span class='badge-missing'>❌ {skill}</span>" for skill in selected_data['Missing Skills']])
                st.markdown(badges, unsafe_allow_html=True)
            else:
                st.success("No missing skills! Perfect match.")
                
            with st.expander("📄 Resume Preview"):
                st.text(selected_data['Resume Text'][:1000] + "... [TRUNCATED]")

        with col_charts:
            # Pie Chart for Skill Match
            match_pct = selected_data["Match Percentage"]
            pie_data = pd.DataFrame({
                "Category": ["Matched", "Missing"],
                "Value": [match_pct, 100 - match_pct]
            })
            fig_pie = px.pie(pie_data, values='Value', names='Category', title=f"Skill Match: {selected_candidate_name}",
                             color="Category", color_discrete_map={"Matched": "#10B981", "Missing": "#EF4444"})
            fig_pie.update_layout(margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.divider()
        
        # Overall Analytics
        st.markdown("### 📈 Overall Comparison")
        fig_bar = px.bar(df_results, x='Candidate', y='Score', color='Status', 
                         title="All Candidate Scores",
                         color_discrete_map={"🟢 High": "#10B981", "🟡 Medium": "#F59E0B", "🔴 Low": "#EF4444"})
        st.plotly_chart(fig_bar, use_container_width=True)
        
        st.divider()

        # ----------------- 7. Model Comparison Section -----------------
        st.markdown("### ⚙️ ML Model Comparison")
        st.markdown("This section compares the performance of the traditional TF-IDF approach vs. the advanced BERT semantic model.")
        
        comparison_df = df_results[["Candidate", "TF-IDF Score", "BERT Score"]]
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.divider()

        # ----------------- 8. Model Evaluation Section -----------------
        if metrics:
            st.markdown("### 🎯 Supervised Model Evaluation")
            st.markdown("Metrics from the `LogisticRegression` model trained on our synthetic dataset using `all-mpnet-base-v2` embeddings.")
            
            e_col1, e_col2 = st.columns([1, 1.5])
            with e_col1:
                st.metric("Model Accuracy", f"{round(metrics['accuracy'] * 100, 2)}%")
                st.markdown("**Classification Report**")
                report_df = pd.DataFrame(metrics['classification_report']).transpose()
                st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)
            
            with e_col2:
                # Confusion Matrix Plotly
                cm = metrics['confusion_matrix']
                fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                                   labels=dict(x="Predicted Label", y="True Label", color="Count"),
                                   x=['No Match (0)', 'Match (1)'],
                                   y=['No Match (0)', 'Match (1)'],
                                   title="Confusion Matrix")
                st.plotly_chart(fig_cm, use_container_width=True)

# ----------------- 9. Footer -----------------
st.markdown("""
    <div class='footer'>
        <strong>AI Resume Ranking System</strong><br>
        Built by [Your Name] | 2026 | [College/University Name]
    </div>
""", unsafe_allow_html=True)
