import streamlit as st
import os
import re

# Import ML + LLM utilities
from ml_model import predict_role
from ollama_utils import (
    extract_skills_section,
    extract_text_from_pdf,
    extract_skills_llm,
    get_required_skills,
    normalize_skill,
    safe_convert,
    suggest_improvements
)

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("🚀 AI Resume Analyzer")
st.write("Upload your resume and get ATS score, skills, and suggestions")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

# -------------------------------
# ROLE INPUT
# -------------------------------
expected_role = st.text_input(
    "Enter your target role (optional)",
    placeholder="Leave empty to use predicted role"
)

# -------------------------------
# MAIN LOGIC
# -------------------------------
def skills_match(left_skill, right_skill):
    left = normalize_skill(left_skill)
    right = normalize_skill(right_skill)

    if not left or not right:
        return False

    if left == right:
        return True

    left_tokens = set(left.split())
    right_tokens = set(right.split())

    if len(left_tokens) == 1:
        return left in right_tokens or left in right

    if len(right_tokens) == 1:
        return right in left_tokens or right in left

    return (
        left_tokens.issubset(right_tokens)
        or right_tokens.issubset(left_tokens)
        or left in right
        or right in left
    )


def unique_normalized_skills(skills):
    unique = []
    seen = set()

    for skill in skills:
        normalized = normalize_skill(skill)
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)

    return unique


GENERIC_SKILL_TERMS = {
    "resume", "sample", "name", "email", "phone", "address", "contact",
    "summary", "profile", "objective", "project", "projects", "work",
    "experience", "responsible", "responsible for", "job", "company",
    "role", "team", "hard working", "quick learner", "good communication",
    "communication skills", "leadership skills", "microsoft office", "curriculum vitae"
}

NOISE_TOKENS = {
    "email", "indeed", "linkedin", "contact", "phone", "address",
    "years", "year", "month", "months", "me", "my", "i", "we",
    "specific", "responsible", "profile", "objective", "france", "paris"
}

CONNECTOR_TOKENS = {
    "and", "or", "in", "on", "to", "for", "of", "with", "at", "from", "by"
}

TECH_SIGNAL_TOKENS = {
    "c", "c++", "cpp", "html", "css", "javascript", "mongodb", "dbms", "oop", "dsa",
    "github", "vscode", "flutterflow", "kaggle", "logical", "thinking", "problem", "solving",
    "planning", "collaboration",
    "python", "java", "sql", "nosql", "excel", "tableau", "power", "bi", "azure",
    "aws", "gcp", "spark", "hadoop", "airflow", "etl", "elt", "dbt", "pandas",
    "numpy", "scikit", "tensorflow", "pytorch", "machine", "learning", "nlp", "llm",
    "database", "databases", "warehousing", "warehouse", "modelling", "modeling", "schema",
    "analytics", "analysis", "data", "lake", "pipelines", "pipeline", "stream", "event",
    "hub", "api", "flask", "django", "react", "node", "git", "docker", "kubernetes",
    "linux", "statistics", "visualization", "forecasting", "regression", "classification",
    "index", "indexes", "indexing", "function", "functions", "webjob", "webjobs",
    "snowflake", "schema", "scema"
}

SHORT_VALID_SKILLS = {"c", "r", "go"}

SECTION_LABELS = {
    "languages", "web tech", "web", "core", "tools", "soft skills", "soft", "frameworks",
    "databases", "platforms", "libraries", "technologies", "technical skills"
}


def is_valid_skill(skill):
    normalized = normalize_skill(skill)
    if not normalized:
        return False

    if normalized in GENERIC_SKILL_TERMS:
        return False

    if normalized.startswith(("responsible", "worked on", "experience in", "knowledge of")):
        return False

    tokens = normalized.split()

    if len(tokens) == 0 or len(tokens) > 4:
        return False

    if tokens[0] in CONNECTOR_TOKENS or tokens[-1] in CONNECTOR_TOKENS:
        return False

    if any(token in NOISE_TOKENS for token in tokens):
        return False

    connector_count = sum(1 for token in tokens if token in CONNECTOR_TOKENS)
    if connector_count >= 2:
        return False

    # Reject noisy tokens that are mostly numeric or too short to be meaningful.
    if any(token.isdigit() for token in tokens):
        return False

    if all(len(token) <= 2 for token in tokens) and normalized not in SHORT_VALID_SKILLS:
        return False

    # Keep only skill-like phrases with at least one technical/domain token.
    if not any(token in TECH_SIGNAL_TOKENS for token in tokens):
        return False

    return True


def extract_skills_from_labeled_lines(skills_text):
    extracted = []

    for raw_line in str(skills_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if ":" in line:
            label, values = line.split(":", 1)
            label_norm = normalize_skill(label)
            values_norm = values.strip()

            # Keep entries from known skills labels; ignore non-skills headings.
            if label_norm and values_norm and any(label_norm.startswith(x) for x in SECTION_LABELS):
                parts = re.split(r"[,|/]", values_norm)
                extracted.extend([part.strip() for part in parts if part.strip()])
        else:
            # Also support plain comma-separated skill lines under Skills section.
            parts = re.split(r"[,|/]", line)
            extracted.extend([part.strip() for part in parts if part.strip()])

    return unique_normalized_skills(extracted)


if uploaded_file is not None:

    # Save uploaded file temporarily
    temp_path = "temp_resume.pdf"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    st.success("✅ Resume uploaded successfully!")

    if st.button("Analyze Resume"):

        with st.spinner("Analyzing your resume..."):

            # -------------------------------
            # TEXT EXTRACTION
            # -------------------------------
            resume_text = extract_text_from_pdf(temp_path)

            # -------------------------------
            # ML PREDICTION
            # -------------------------------
            predicted_role = predict_role(resume_text)
            if not expected_role.strip():
                expected_role = predicted_role
                st.info(f"No target role provided. Using predicted role: {predicted_role}")

            # -------------------------------
            # LLM - EXTRACT SKILLS
            # -------------------------------
            skills_section_text = extract_skills_section(resume_text)

            if not skills_section_text:
                st.error("⚠️ Skills section not found in the resume. Add a clear 'Skills' heading.")
                st.stop()

            def extract_skills_rule_based(skills_text):
                structured = extract_skills_from_labeled_lines(skills_text)
                text = skills_text.lower()
                phrases = re.findall(
                    r"\b[a-zA-Z][a-zA-Z0-9+#.-]{0,}(?:\s+[a-zA-Z][a-zA-Z0-9+#.-]{0,}){0,3}\b",
                    text,
                )

                # Remove junk words
                blacklist = {
                    "resume", "sample", "name", "email", "phone",
                    "work", "experience", "summary", "responsible",
                    "company", "role", "project"
                }

                cleaned = []

                for p in phrases:
                    p = p.strip()
                    if p not in blacklist and len(p) > 3:
                        cleaned.append(p)

                combined = unique_normalized_skills(structured + cleaned)
                return combined[:200]
            
            skills_raw = extract_skills_llm(skills_section_text)
            resume_skills_llm = safe_convert(skills_raw)

            resume_skills_rule = extract_skills_rule_based(skills_section_text)
            resume_skills = unique_normalized_skills(resume_skills_llm + resume_skills_rule)

            resume_skills = [
                s for s in resume_skills
                if is_valid_skill(s)
            ]

            # STEP 2 — Validate against resume text
            skills_section_lower = skills_section_text.lower()

            resume_skills = [
                s for s in resume_skills
                if normalize_skill(s) in normalize_skill(skills_section_lower)
            ]

            # STEP 3 — Fallback if still empty
            if not resume_skills:
                st.warning("⚠️ Could not extract valid skills from the LLM response. Using keyword fallback.")
                fallback_skills = re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.-]{1,}(?:\s+[a-zA-Z][a-zA-Z0-9+#.-]{1,}){0,2}\b", skills_section_lower)
                resume_skills = [s for s in unique_normalized_skills(fallback_skills) if is_valid_skill(s)]

            # DEBUG (temporary)
            st.write("DEBUG Resume Skills:", resume_skills)

            # -------------------------------
            # LLM - REQUIRED SKILLS
            # -------------------------------
            required_raw = get_required_skills(expected_role)
            required_skills = unique_normalized_skills(safe_convert(required_raw))

            if not required_skills:
                required_skills = unique_normalized_skills(
                    re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.-]{1,}(?:\s+[a-zA-Z][a-zA-Z0-9+#.-]{1,}){0,2}\b", str(required_raw).lower())
                )

            required_skills = [s for s in required_skills if is_valid_skill(s)]

            # DEBUG (temporary)
            st.write("DEBUG Required Skills:", required_skills)

            if not required_skills:
                st.warning("⚠️ Required skills not generated properly.")

            # Normalize
            resume_skills = unique_normalized_skills(resume_skills)
            required_skills = unique_normalized_skills(required_skills)

            # -------------------------------
            # ATS SCORE CALCULATION
            # -------------------------------
            
            matched_skills = []
            for req in required_skills:
                for res in resume_skills:
                    if skills_match(req, res):
                        matched_skills.append(req)
                        break

            matched_skills = unique_normalized_skills(matched_skills)

            # Missing skills
            missing_skills = [s for s in required_skills if s not in matched_skills]

            ats_score = (
                (len(matched_skills) / len(required_skills)) * 100
                if required_skills else 0
            )

            # -------------------------------
            # SKILL RANKING
            # -------------------------------
            ranked_skills = sorted(
                resume_skills,
                key=lambda x: any(skills_match(x, req) for req in required_skills),
                reverse=True
            )

            # -------------------------------
            # SUGGESTIONS (LLM)
            # -------------------------------
            short_text = resume_text[:2000]

            suggestions = suggest_improvements(
                short_text,
                expected_role,
                missing_skills,
                matched_skills=matched_skills,
                resume_skills=ranked_skills,
                ats_score=round(ats_score, 2),
            )

        # -------------------------------
        # OUTPUT SECTION
        # -------------------------------
        st.subheader("📊 Analysis Results")

        st.write("**🎯 Predicted Role (ML):**", predicted_role)
        st.write("**🎯 Target Role (User):**", expected_role)

        st.metric("📈 ATS Score", f"{ats_score:.2f}%")

        st.subheader("✅ Matched Skills")
        st.write(matched_skills if matched_skills else "No strong matches found")

        st.subheader("📌 Missing Skills")
        st.write(missing_skills if missing_skills else "You're well aligned!")

        st.subheader("📊 Ranked Skills")
        if ranked_skills:
            st.write(ranked_skills)
        else:
            st.write("No skills detected")

        st.subheader("💡 Suggestions")
        st.write(suggestions)

        st.success("✅ Analysis Complete!")

    # Cleanup (optional)
    if os.path.exists(temp_path):
        os.remove(temp_path)

else:
    st.info("📌 Upload a resume and enter your target role to begin.")