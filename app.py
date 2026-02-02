from flask import Flask, request, render_template
import os, re
import docx2txt
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- TEXT EXTRACTION ----------------
def extract_text(path):
    if path.endswith(".pdf"):
        text = ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for p in reader.pages:
                if p.extract_text():
                    text += p.extract_text()
        return text
    if path.endswith(".docx"):
        return docx2txt.process(path)
    return ""

# ---------------- NORMALIZATION ----------------
SKILL_MAP = {
    "internship": "intern",
    "trainee": "intern",
    "student": "intern",

    "photoshop": "photoshop",
    "illustrator": "illustrator",
    "indesign": "indesign",
    "figma": "figma",
    "canva": "canva",
    "layout": "layout",
    "branding": "branding",
    "architect": "architecture",
    "interior": "interior design",
    "autocad": "autocad",
    "revit": "revit",
    "sketchup": "sketchup",
    "render": "3d rendering",
    "boq": "bill of quantity",
    "drawings": "technical drawings",

    "lead": "lead generation",
    "crm": "crm",
    "b2b": "b2b",
    "inventory": "inventory",
    "po": "purchase order",
    "campaign": "campaign",
    "marketing": "marketing",
    "sales": "sales",

    "gst": "gst",
    "tds": "tds",
    "tally": "tally",
    "reconciliation": "reconciliation",
    "budget": "budgeting",
    "forecast": "forecasting",
    "mis": "mis reporting",

    "recruitment": "recruitment",
    "hiring": "recruitment",
    "resume": "resume screening",
    "interview": "interview coordination",
    "onboarding": "onboarding",
    "hr": "human resources"
}

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    for k, v in SKILL_MAP.items():
        text = re.sub(rf"\b{k}\b", v, text)
    return re.sub(r"\s+", " ", text).strip()

# ---------------- JD KEYWORDS ----------------
def extract_keywords(jd):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1,2),
        max_features=40
    )
    vectorizer.fit([jd])
    return vectorizer.get_feature_names_out()
# ---------------- hybrid role bonus ----------------
def hybrid_role_bonus(resume_text):
    """
    Automatically detects hybrid skill combinations
    and gives a bonus if 2+ role clusters are present.
    """

    ROLE_CLUSTERS = {
        "sales": [
            "sales", "lead generation", "crm",
            "client", "follow up", "telecalling"
        ],
        "marketing": [
            "marketing", "campaign", "promotion",
            "branding", "market research", "presentation"
        ],
        "design": [
            "photoshop", "illustrator", "design",
            "layout", "visual", "branding"
        ],
        "architecture": [
            "architecture", "interior design",
            "autocad", "revit", "sketchup",
            "drawings", "boq", "render"
        ],
        "finance": [
            "finance", "gst", "tds",
            "budget", "forecast", "mis"
        ],
        "accounts": [
            "accounting", "tally", "reconciliation",
            "ledger", "invoice", "balance sheet"
        ],
        "purchase": [
            "purchase", "vendor", "procurement",
            "po", "quotation", "inventory"
        ],
        "facility": [
            "facility", "maintenance", "housekeeping",
            "vendor coordination", "operations"
        ],
        "community": [
            "community", "member", "events",
            "engagement", "coordination"
        ],
        "hr": [
            "recruitment", "resume screening",
            "interview", "onboarding", "hr"
        ],
        "project": [
            "project", "execution", "timeline",
            "coordination", "site", "delivery"
        ]
    }

    matched_clusters = 0

    for cluster_keywords in ROLE_CLUSTERS.values():
        hits = sum(1 for k in cluster_keywords if k in resume_text)
        if hits >= 2:   # cluster detected
            matched_clusters += 1

    # Hybrid logic
    if matched_clusters >= 2:
        return 0.10   # +10% bonus
    if matched_clusters >= 3:
        return 0.15   # +15% bonus (strong hybrid)

    return 0.0


# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/matcher", methods=["POST"])
def matcher():
    jd_text = normalize(request.form.get("job_description"))
    resumes = request.files.getlist("resumes")

    resume_texts, filenames = [], []

    for r in resumes:
        path = os.path.join(app.config["UPLOAD_FOLDER"], r.filename)
        r.save(path)
        resume_texts.append(normalize(extract_text(path)))
        filenames.append(r.filename)

    # TF-IDF similarity
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    vectors = tfidf.fit_transform([jd_text] + resume_texts).toarray()
    tfidf_scores = cosine_similarity([vectors[0]], vectors[1:])[0]

    # Semantic similarity
    jd_emb = semantic_model.encode(jd_text, convert_to_tensor=True)
    res_emb = semantic_model.encode(resume_texts, convert_to_tensor=True)
    semantic_scores = util.cos_sim(jd_emb, res_emb)[0].tolist()

    jd_keywords = extract_keywords(jd_text)

    results = []

    for tf, sem, txt, name in zip(tfidf_scores, semantic_scores, resume_texts, filenames):
        keyword_match = sum(1 for k in jd_keywords if k in txt)
        keyword_score = keyword_match / max(len(jd_keywords), 1)

        bonus = hybrid_role_bonus(txt)

        final_score = (
            0.50 * sem +
            0.30 * keyword_score +
            0.20 * tf +
            bonus
        ) * 100


        final_score = round(final_score, 2)

        if final_score >= 75:
            label = "Strong Match"
        elif final_score >= 50:
            label = "Medium Match"
        else:
            label = "Low Match"

        results.append((name, final_score, label))

    results.sort(key=lambda x: x[1], reverse=True)

    return render_template(
        "index.html",
        results=results
    )

# ---------------- MAIN ----------------
if __name__ == "__main__":
    import os
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
