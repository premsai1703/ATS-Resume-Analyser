import requests
import pdfplumber
import ast
import re


def normalize_skill(text):
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    text = text.strip().lower()
    text = re.sub(r"[\-_\/]+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_skill_list(text):
    if text is None:
        return []

    if isinstance(text, list):
        raw_items = text
    else:
        if not isinstance(text, str):
            text = str(text)

        stripped = text.strip()
        if not stripped:
            return []

        raw_items = []

        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, (list, tuple, set)):
                raw_items = list(parsed)
        except Exception:
            pass

        # If the model wraps the list with extra text, extract list-like blocks.
        if not raw_items:
            for candidate in re.findall(r"\[[\s\S]*?\]", stripped):
                try:
                    parsed = ast.literal_eval(candidate)
                    if isinstance(parsed, (list, tuple, set)):
                        raw_items = list(parsed)
                        break
                except Exception:
                    continue

        if not raw_items:
            lines = [line.strip(" -*•\t") for line in stripped.splitlines()]
            bullet_items = [line for line in lines if line]

            if len(bullet_items) > 1:
                raw_items = bullet_items
            else:
                raw_items = [part.strip() for part in re.split(r"[,;]", stripped)]

    cleaned = []
    seen = set()

    for item in raw_items:
        skill = normalize_skill(re.sub(r"^\d+[.)]\s*", "", str(item)))
        if not skill:
            continue

        if len(skill.split()) > 4:
            continue

        if skill not in seen:
            seen.add(skill)
            cleaned.append(skill)

    return cleaned

# PDF extraction
def extract_text_from_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text


# Ollama communication
def ask_ollama(prompt, num_predict=300, temperature=0.3):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma3:1b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict
            }
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def normalize_suggestions(raw_text):
    if not raw_text:
        return ""

    lines = [line.strip() for line in str(raw_text).splitlines() if line.strip()]
    bullet_lines = []

    for line in lines:
        cleaned = re.sub(r"^\d+[.)]\s*", "", line)
        cleaned = cleaned.lstrip("-• ").strip()
        if cleaned:
            bullet_lines.append(cleaned)

    if not bullet_lines:
        # Fallback: split long paragraph into short sentence bullets.
        sentence_parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", str(raw_text)) if part.strip()]
        bullet_lines = sentence_parts[:5]

    # Keep only first 5 bullets and render consistently.
    return "\n".join(f"- {line}" for line in bullet_lines[:5])


def build_text_windows(text, window_size=1600, stride=1100, max_windows=6):
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []

    if len(cleaned) <= window_size:
        return [cleaned]

    windows = []
    start = 0

    while start < len(cleaned) and len(windows) < max_windows:
        windows.append(cleaned[start:start + window_size])
        start += stride

    # Ensure the tail section is included for long resumes.
    tail = cleaned[-window_size:]
    if tail and tail not in windows and len(windows) < (max_windows + 1):
        windows.append(tail)

    return windows


def extract_skills_section(resume_text):
    lines = [line.strip() for line in str(resume_text or "").splitlines()]
    cleaned_lines = [line for line in lines if line]

    if not cleaned_lines:
        return ""

    start_pattern = re.compile(
        r"^(skills?|technical skills?|core competencies|competencies|tech stack|tools(?: and technologies)?)\b[:\-]?$",
        re.IGNORECASE,
    )
    end_pattern = re.compile(
        r"^(summary|profile|objective|experience|work experience|employment|projects?|education|certifications?|achievements?|awards?|publications?|languages?|interests?|hobbies|contact)\b[:\-]?$",
        re.IGNORECASE,
    )

    start_index = -1
    for idx, line in enumerate(cleaned_lines):
        normalized = re.sub(r"\s+", " ", line).strip().lower()
        if start_pattern.match(normalized):
            start_index = idx + 1
            break

    if start_index == -1 or start_index >= len(cleaned_lines):
        return ""

    section_lines = []
    for idx in range(start_index, len(cleaned_lines)):
        normalized = re.sub(r"\s+", " ", cleaned_lines[idx]).strip().lower()
        if end_pattern.match(normalized):
            break
        section_lines.append(cleaned_lines[idx])

    return "\n".join(section_lines).strip()

# Skill extraction
def extract_skills_llm(resume_text):
    windows = build_text_windows(resume_text, window_size=1600, stride=1100, max_windows=6)
    all_skills = []

    for chunk in windows:
        prompt = f"""
        Extract professional skills from this resume snippet.

        STRICT RULES:
        - Only include real skills mentioned in the text
        - Do NOT guess or infer anything
        - Do NOT include generic words like "resume", "work", "team"
        - Skills can include:
            • technical skills (python, excel, sql)
            • tools/software (photoshop, power bi, aws)
            • domain skills (data analysis, marketing, accounting)
            • soft skills ONLY if clearly mentioned (communication, leadership)
        - Each skill must be 1–4 words
        - Return ONLY a Python list
        - Use lowercase
        - No explanation or extra text

        Resume snippet:
        {chunk}
        """

        raw = ask_ollama(prompt, num_predict=350, temperature=0.15)
        all_skills.extend(safe_convert(raw))

    # Return list directly; safe_convert in app can consume lists too.
    return list(dict.fromkeys(all_skills))

def safe_convert(text):
    return parse_skill_list(text)

# Suggestions
def suggest_improvements(
    resume_text,
    expected_role,
    missing_skills,
    matched_skills=None,
    resume_skills=None,
    ats_score=None,
):
    matched_skills = matched_skills or []
    resume_skills = resume_skills or []
    missing_skills = missing_skills or []

    missing_focus = missing_skills[:8]
    matched_focus = matched_skills[:6]
    resume_focus = resume_skills[:10]

    prompt = f"""
    Give contextual resume improvement suggestions.

    Target role: {expected_role}
    ATS score: {ats_score}
    Missing skills: {missing_focus}
    Already matched skills: {matched_focus}
    Extracted resume skills: {resume_focus}

    Resume excerpt:
    {resume_text[:1200]}

    RULES:
    - Only bullet points
    - Max 5 points
    - Each bullet must reference at least one missing skill when available
    - Suggestions must be specific to the target role and current profile
    - Include what to add and where to add it (skills section, project bullet, experience bullet, summary)
    - Keep each point to one concise sentence (under 18 words)
    - No headings or intro text

    """

    raw = ask_ollama(prompt, num_predict=700, temperature=0.2)
    return normalize_suggestions(raw)

# Skills required for role
def get_required_skills(expected_role):
    prompt = f"""
    List important skills required for a {expected_role}.

    STRICT RULES:
    - Return ONLY a Python list
    - NO explanation
    - NO extra text
    - Use lowercase
    - Each skill must be 1–3 words
    """
    
    return ask_ollama(prompt)