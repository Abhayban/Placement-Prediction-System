import requests
import sys
import json
from pypdf import PdfReader


# 📄 Read PDF
def read_file(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content

    return text


# 🤖 Call Ollama
def ats_extractor(resume_text):

    prompt = f"""
You are an AI system designed to analyze student resumes and extract structured information for placement prediction.

Your task is to:
1. Carefully read the provided resume text.
2. Extract relevant information.
3. Output ONLY in a strict key:value format (no explanations, no extra text).
4. Assign scores based on evidence present in the resume.

-------------------------------
📌 OUTPUT FORMAT RULES:
-------------------------------
- Output must be in key:value pairs.
- Each key must appear exactly once.
- If a value is not found:
  - For CGPA and core CS subjects → return 0
  - For skills → return 0
- Scores must be between 0 to 10 (integers only).
- Do NOT hallucinate or assume missing data.

-------------------------------
📌 KEYS TO EXTRACT:
-------------------------------

[Basic Information]
CGPA:   (If not found → -1)

-------------------------------
[Core CS Subjects Scores] (0–10, 0 if not found, if mentioned once → integer value of cgpa)
-------------------------------
Data Structures and Algorithms:
Operating Systems:
Database Management Systems:
Computer Networks:
Object Oriented Programming:

-------------------------------
[Technical Skills Scores] (0–10, 0 if not found)
Score based on depth, projects, and usage:
-------------------------------
C++:
Java:
Python:
JavaScript:
SQL:
Machine Learning:
Deep Learning:
Web Development:
Android Development:
Cloud Computing:
Cybersecurity:

-------------------------------
[Experience] (0–10)
-------------------------------
Experience:

-------------------------------
[Soft Skills & Activities] (0–10)
-------------------------------
Communication Skills:
Extracurricular Activities:

-------------------------------
📌 SCORING GUIDELINES:
-------------------------------

1. Core CS Subjects:
- If mentioned once → integer value of cgpa
- Use grades, coursework, certifications, or strong project relevance.
- If no explicit or implicit evidence → 0

2. Technical Skills:
- 0 = Not mentioned
- 2–4 = Basic mention
- 5–7 = Used in projects/internships
- 8–10 = Strong expertise, multiple projects, or achievements

3. Experience (Internships / Work Experience):
Evaluate based on:
- Number of internships/jobs
- Company quality (startup / reputed company / MNC)
- Paid vs unpaid (paid preferred)
- Role relevance (technical roles weighted higher)
- Work description (real impact vs generic tasks)

Scoring:
- 0 = No experience
- 2–3 = Basic/unpaid internship with little detail
- 4–6 = 1–2 internships with moderate relevance
- 7–8 = Good internships with strong technical contribution
- 9–10 = Multiple high-quality internships / top companies / impactful work

4. Communication Skills:
- Based on roles (leadership, presentations, debates, etc.)
- Clubs, public speaking, teamwork increase score

5. Extracurricular Activities:
- Based on participation in clubs, competitions, volunteering, sports, etc.

-------------------------------
📌 IMPORTANT CONSTRAINTS:
-------------------------------
- Do NOT infer CGPA or subject knowledge unless clearly supported.
- Do NOT guess missing academic data.
- Be strict and conservative in scoring.
- Output must be clean and machine-readable.

-------------------------------
📌 INPUT:
-------------------------------
{resume_text}

-------------------------------
📌 OUTPUT:
-------------------------------
- Only key:value pairs
- Return ONLY valid JSON
- -1 only for cgpa else 0
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    data = response.json()
    return data.get("response", "")


# 🧹 Clean JSON safely
def clean_json(text):
    if not text:
        return ""

    text = text.strip()

    # Remove markdown blocks if present
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            if "{" in part:
                text = part
                break

    # Keep only JSON portion
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1:
        text = text[start:end+1]

    return text.strip()


# Main
if __name__ == "__main__":

    file_path = sys.argv[1]

    resume_text = read_file(file_path)
    result = ats_extractor(resume_text)
    print(result)

        