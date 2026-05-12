import streamlit as st
import pandas as pd
from collections import Counter
import json
import plotly.express as px
from rapidfuzz import process, fuzz  # For better title matching

st.set_page_config(page_title="Skills of the Future", layout="wide")
st.title("🚀 Skills of the Future – Job Title Matching + IT Skills Analysis")

# ====================== SIDEBAR ======================
st.sidebar.header("Configuration")
match_threshold = st.sidebar.slider("Matching Confidence (%)", 60, 95, 75)
high_pay_threshold = st.sidebar.slider("High-Pay Threshold (SGD)", 4000, 15000, 6000)

# ====================== LOAD REFERENCE DATASET ======================
@st.cache_data
def load_reference_data():
    try:
        #ref_path = "\\wsl.localhost\Ubuntu\home\mychu\my_app\JobsDatasetProcessed.csv"  # Change if path is different
        ref_path = "/home/mychu/my_app/JobsDatasetProcessed.csv"
        ref_df = pd.read_csv(ref_path, low_memory=False)
        st.success(f"✅ Loaded Reference Dataset: {len(ref_df):,} jobs")
        return ref_df
    except FileNotFoundError:
        st.error("❌ Reference file 'JobsDatasetProcessed.csv' not found!")
        st.info("Please upload it or place it in the attachments folder.")
        return None

ref_df = load_reference_data()

# ====================== UPLOAD USER FILE ======================
uploaded_file = st.file_uploader("Upload your job postings CSV (with 'Job Title' column)", 
                                type=["csv", "txt"])

if uploaded_file and ref_df is not None:
    # Load user data
    user_df = pd.read_csv(uploaded_file, low_memory=False)
    st.success(f"✅ Uploaded {len(user_df):,} job records")
    
    # Standardize column name
    if 'Job Title' not in user_df.columns and 'title' in user_df.columns:
        user_df = user_df.rename(columns={'title': 'Job Title'})
    
    if 'Job Title' not in user_df.columns:
        st.error("Uploaded file must contain a 'Job Title' column!")
        st.stop()
    
    # ====================== MATCHING ======================
    st.subheader("🔗 Matching Job Titles...")
    progress_bar = st.progress(0)
    
    def find_best_match(title, ref_titles):
        if not isinstance(title, str):
            return None, 0
        match = process.extractOne(title, ref_titles, scorer=fuzz.token_sort_ratio)
        if match and match[1] >= match_threshold:
            return match[0], match[1]
        return None, 0
    
    ref_titles = ref_df['Job Title'].astype(str).tolist()
    
    matches = []
    for i, title in enumerate(user_df['Job Title']):
        best_match, score = find_best_match(title, ref_titles)
        matches.append((best_match, score))
        if i % 50 == 0:
            progress_bar.progress(min(int((i+1)/len(user_df)*100), 100))
    
    progress_bar.progress(100)
    
    user_df['Matched_Job_Title'] = [m[0] for m in matches]
    user_df['Match_Score'] = [m[1] for m in matches]
    
    # Merge with reference data
    merged = user_df.merge(ref_df[['Job Title', 'IT Skills']], 
                          left_on='Matched_Job_Title', 
                          right_on='Job Title', 
                          how='left')
    
    st.success(f"✅ Successfully matched {merged['IT Skills'].notna().sum():,} jobs")
    
    # ====================== ANALYSIS ======================
    # Extract IT Skills
    def parse_it_skills(skill_str):
        if pd.isna(skill_str):
            return []
        try:
            if isinstance(skill_str, str):
                skills = json.loads(skill_str) if skill_str.strip().startswith('[') else skill_str.split(',')
                return [s.strip() for s in skills if s.strip()]
        except:
            return [skill_str.strip()] if isinstance(skill_str, str) else []
        return []
    
    merged['IT_Skills_List'] = merged['IT Skills'].apply(parse_it_skills)
    
    # Flatten all skills
    all_skills = []
    for skills in merged['IT_Skills_List']:
        all_skills.extend(skills)
    
    skill_counts = Counter(all_skills)
    top_skills = pd.DataFrame(skill_counts.most_common(20), columns=['IT Skill', 'Frequency'])
    
    # ====================== DISPLAY ======================
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Uploaded Jobs", len(user_df))
        st.metric("Successfully Matched", merged['IT Skills'].notna().sum())
    
    with col2:
        st.metric("Unique IT Skills Found", len(top_skills))
    
    st.subheader("🏆 Top IT Skills in Your Dataset")
    fig = px.bar(top_skills.head(15), x='Frequency', y='IT Skill', orientation='h',
                 title="Top 15 IT Skills")
    st.plotly_chart(fig, use_container_width=True)
    
    st.dataframe(top_skills.head(20), use_container_width=True)
    
    # Download results
    csv = merged.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Full Matched Results", csv, "matched_jobs_with_skills.csv", "text/csv")

else:
    st.info("👆 Please upload your CSV file and ensure 'JobsDatasetProcessed.csv' is available.")

st.caption("Enhanced with fuzzy matching + IT Skills extraction")