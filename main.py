# =========================
# IMPORTS
# =========================
import os
import re
import shutil
import logging
import pandas as pd

from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS

from PyPDF2 import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import logging as hf_logging

# =========================
# FLASK SETUP
# =========================
app = Flask(__name__)
CORS(app)

# =========================
# ENV + LOGGING
# =========================
#this two file are used to run project when minilm model available in local 
# cache.uncomment this below two lines for running project second time and onward

# os.environ["TRANSFORMERS_OFFLINE"] = "1"
# os.environ["HF_HUB_OFFLINE"] = "1"

hf_logging.set_verbosity_error()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# =========================
# CONFIG
# =========================
JOB_FILE = "data/job_description.txt"
RESUME_FOLDER = "data/resumes"
OUTPUT_FILE = "output/results.csv"

SHORTLIST_THRESHOLD = 65

# =========================
# LOAD MODEL ONCE
# =========================

print("Loading model...")
# uncomment the line below for using the model from local cache 
# model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.")

# =========================
# TEXT EXTRACTION
# =========================
def extract_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

def extract_docx(path):
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

# =========================
# SECTION SPLITTING
# =========================
def split_sections(text):
    text_lower = text.lower()

    sections = {"skills": "", "experience": "", "education": ""}

    skills_match = re.search(r"(skills.*?)(experience|education|$)", text_lower, re.DOTALL)
    exp_match = re.search(r"(experience.*?)(education|$)", text_lower, re.DOTALL)
    edu_match = re.search(r"(education.*)", text_lower, re.DOTALL)

    if skills_match:
        sections["skills"] = skills_match.group(1)
    if exp_match:
        sections["experience"] = exp_match.group(1)
    if edu_match:
        sections["education"] = edu_match.group(1)

    # fallback
    if not any(sections.values()):
        sections["skills"] = text_lower

    return sections

# =========================
# EXPERIENCE EXTRACTION
# =========================
def extract_years(text):
    matches = re.findall(r"(\d+)\s*(?:\+?\s*)?(?:years?|yrs?)", text.lower())
    if matches:
        return max([int(m) for m in matches])
    return 0

# =========================
# SKILL EXTRACTION
# =========================
def extract_skills(text):
    skill_list = [
        "python","java","c++","flask","django","spring",
        "sql","mongodb","aws","docker","kubernetes",
        "machine learning","nlp","react","node.js",
        "api","rest","backend","microservices"
    ]

    text = text.lower()
    return list(set([s for s in skill_list if s in text]))

# =========================
# KEYWORD SCORE
# =========================
def keyword_score(jd_skills, resume_skills):
    if not jd_skills:
        return 0
    matched = set(jd_skills) & set(resume_skills)
    return (len(matched) / len(jd_skills)) * 100

# =========================
# EXPERIENCE SCORE (CALIBRATED)
# =========================
def experience_score(required, actual):
    if required == 0:
        return 60
    return min(actual / required, 1) * 80 + 20

# =========================
# SECTION BONUS
# =========================
def section_bonus(sections):
    score = 0
    if sections["skills"]:
        score += 30
    if sections["experience"]:
        score += 40
    if sections["education"]:
        score += 30
    return score

# =========================
# MAIN PIPELINE
# =========================
def main():

    os.makedirs("output", exist_ok=True)

    with open(JOB_FILE, "r", encoding="utf-8") as f:
        job_desc = f.read().lower()

    required_years = extract_years(job_desc)

    job_embedding = model.encode([job_desc])

    jd_skills = extract_skills(job_desc)

    results = []

    for file in os.listdir(RESUME_FOLDER):

        path = os.path.join(RESUME_FOLDER, file)

        if file.endswith(".pdf"):
            text = extract_pdf(path)
        elif file.endswith(".docx"):
            text = extract_docx(path)
        else:
            continue

        if not text.strip():
            continue

        sections = split_sections(text)

        # ---------- SEMANTIC ----------
        section_score = 0
        for content in sections.values():
            if content.strip():
                emb = model.encode([content])
                sim = cosine_similarity(job_embedding, emb)[0][0]
                section_score += sim

        semantic_score = min(section_score * 120, 100)

        # ---------- KEYWORD ----------
        resume_skills = extract_skills(text)
        kw_score = keyword_score(jd_skills, resume_skills)

        # ---------- EXPERIENCE ----------
        resume_years = extract_years(text)
        exp_score = experience_score(required_years, resume_years)

        # ---------- SECTION ----------
        sec_score = section_bonus(sections)

        # ---------- FINAL SCORE (CALIBRATED) ----------
        final_score = (
            kw_score * 0.5 +
            semantic_score * 0.2 +
            exp_score * 0.1 +
            sec_score * 0.2
        )

        shortlisted = "YES" if final_score >= SHORTLIST_THRESHOLD else "NO"

        print(f"{file} → KW:{kw_score:.1f} SEM:{semantic_score:.1f} EXP:{exp_score:.1f} FINAL:{final_score:.1f}")

        results.append([
            file,
            round(kw_score, 2),
            round(semantic_score, 2),
            resume_years,
            round(final_score, 2),
            shortlisted
        ])

    df = pd.DataFrame(results, columns=[
        "Resume",
        "Keyword Score",
        "Semantic Score",
        "Experience (Years)",
        "Final Score",
        "Shortlisted"
    ])

    df = df.sort_values(by="Final Score", ascending=False)
    df.to_csv(OUTPUT_FILE, index=False)

# =========================
# API ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_files():
    try:
        files = request.files.getlist("resumes")
        job_desc = request.form.get("job_description")

        if not job_desc:
            return jsonify({"error": "Job description missing"}), 400

        os.makedirs("data", exist_ok=True)
        with open(JOB_FILE, "w", encoding="utf-8") as f:
            f.write(job_desc)

        if os.path.exists(RESUME_FOLDER):
            shutil.rmtree(RESUME_FOLDER)
        os.makedirs(RESUME_FOLDER, exist_ok=True)

        for file in files:
            file.save(os.path.join(RESUME_FOLDER, file.filename))

        main()

        df = pd.read_csv(OUTPUT_FILE)
        return df.to_json(orient="records")

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download")
def download():
    return send_file(OUTPUT_FILE, as_attachment=True)

@app.route('/data/resumes/<filename>')
def serve_resume(filename):
    return send_file(os.path.join(RESUME_FOLDER, filename))

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)