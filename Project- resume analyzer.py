from typing import TypedDict, List, Dict, NotRequired
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from tavily import TavilyClient 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import time
import os
import sys
from pathlib import Path
 
load_dotenv()
tavily: TavilyClient | None = None
llm: ChatGoogleGenerativeAI | None = None

def initialize_clients() -> None:
    placeholder_prefixes = ("your_", "replace_", "change_", "<")
    missing = [
        name
        for name in ("GOOGLE_API_KEY", "TAVILY_API_KEY")
        if not os.getenv(name)
        or os.getenv(name, "").strip().lower().startswith(placeholder_prefixes)
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    global tavily, llm
    tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.environ["GOOGLE_API_KEY"],
    )

def require_llm() -> ChatGoogleGenerativeAI:
    if llm is None:
        raise RuntimeError("Gemini client has not been initialized")
    return llm

def require_tavily() -> TavilyClient:
    if tavily is None:
        raise RuntimeError("Tavily client has not been initialized")
    return tavily

from PyPDF2 import PdfReader

def read_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Resume PDF not found: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise ValueError(f"Could not read resume PDF: {pdf_path}") from exc

    if reader.is_encrypted:
        raise ValueError(
            f"Resume PDF is encrypted and cannot be read: {pdf_path}"
        )

    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)

    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError(
            f"No extractable text found in resume PDF: {pdf_path}"
        )

    return text

class ResumeAnalyzerState(TypedDict, total=False): 

    # Inputs
    job_description: str
    resume_text: str 

    # Parsed Resume
    candidate_name: NotRequired[str]
    email: NotRequired[str]
    phone: NotRequired[str]
    skills: NotRequired[List[str]]
    experience: NotRequired[List[Dict]]
    education: NotRequired[List[Dict]]
    certifications: NotRequired[List[str]]
    projects: NotRequired[List[Dict]] 

    # Job Analysis
    required_skills: NotRequired[List[str]]
    preferred_skills: NotRequired[List[str]]
    required_experience_years: NotRequired[int] 

    # Matching Results
    matched_skills: NotRequired[List[str]]
    missing_skills: NotRequired[List[str]] 

    # Agent Outputs
    strengths: NotRequired[List[str]]
    weaknesses: NotRequired[List[str]]
    recommendations: NotRequired[List[str]]
    recommended_courses: NotRequired[List[Dict]] 

    # Validation
    validation_status: NotRequired[str]
    retries: NotRequired[int] 

    # Final Output
    final_report: NotRequired[str]
 
class ResumeOutput(BaseModel):
    candidate_name: str = ""
    email: str = ""
    phone: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[Dict] = Field(default_factory=list)
    education: List[Dict] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    projects: List[Dict] = Field(default_factory=list)
 

def resume_parser_agent(state: ResumeAnalyzerState):
    resume_text = state["resume_text"]
    current_llm = require_llm()
    prompt = f"""
    Extract the following information from the resume.
    Return ONLY valid JSON.
    {{

    "candidate_name": "",
    "email": "",
    "phone": "",
    "skills": [],
    "experience": [],
    "education": [],
    "certifications": [],
    "projects": []
    }}

    Resume:

    {resume_text}

    """


    structured_llm = current_llm.with_structured_output(ResumeOutput)
    response = structured_llm.invoke([HumanMessage(content=prompt)])
    return response.model_dump()
 

class JobDescriptionOutput(BaseModel):
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    required_experience_years: int = 0 

def normalize_skill(skill: str) -> str:
    return skill.strip().lower()

def job_description_analyzer(state: ResumeAnalyzerState):
    job_description = state["job_description"]
    structured_llm = require_llm().with_structured_output(JobDescriptionOutput)

    prompt = f"""
    Analyze the following job description and extract the required information.
    Return ONLY valid JSON.
    {{

    "required_skills": [],
    "preferred_skills": [],
    "required_experience_years": 0
    }}

    Return ONLY valid JSON.

    Job Description:
    {job_description}

    """

    response = structured_llm.invoke(
    [HumanMessage(content=prompt)]
    )
    return response.model_dump()
 

def skill_matching_agent(state: ResumeAnalyzerState):
    # Normalize resume skills
    resume_skills = {
        normalize_skill(skill)
        for skill in state.get("skills", [])
    }
    # Get required skills from job description
    required_skills = state.get("required_skills", [])
    # Identify matched skills
    matched_skills = [skill
        for skill in required_skills
        if normalize_skill(skill) in resume_skills
    ]
    # Identify missing skills
    missing_skills = [
        skill
        for skill in required_skills
        if normalize_skill(skill) not in resume_skills
    ] 

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills

    } 

def _tavily_search(query: str, *, attempts: int = 3, max_results: int = 4) -> list[Document]:
    last_err: Exception | None = None
    client = require_tavily()
    for n in range(attempts):
        try:
            payload = client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",       # 'basic' is far more stable on the free tier
                topic="general",            # 'general' often returns stale cached pages for "current X" questions                    
                timeout=20,
            )
            return [
                Document(
                    page_content=r.get("content", ""),
                    metadata={"source": "web", "url": r.get("url"), "published": r.get("published_date")},
                )
                for r in payload.get("results", [])
            ]
        except Exception as exc:                       # noqa: BLE001
            last_err = exc
            print(f"[web_search] attempt {n+1}/{attempts} failed: {type(exc).__name__}: {exc}")
            time.sleep(1.5 * (n + 1))
    print(f"[web_search] giving up after {attempts} attempts; last error: {last_err}")
    return []

def tavily_search_agent(state: ResumeAnalyzerState):
    missing_skills = state["missing_skills"]
    # Get previously recommended courses
    recommended_courses = state.get("recommended_courses", [])
    # Identify skills that already have courses
    covered_skills = {
        normalize_skill(item["skill"])
        for item in recommended_courses
        if item.get("skill") and item.get("courses")
    }
    # Search only for skills without courses
    skills_to_search = [
        skill for skill in missing_skills
        if normalize_skill(skill) not in covered_skills
    ] 
    

    for skill in skills_to_search:
        query = f"best free online courses to learn {skill} with certification"
        results = _tavily_search(query)
        courses = []
        for doc in results[:3]:
            courses.append({
            "title": doc.metadata.get("url", ""),
            "url": doc.metadata.get("url", ""),
            "description": doc.page_content
            })
        recommended_courses = [
            item for item in recommended_courses
            if normalize_skill(item.get("skill", "")) != normalize_skill(skill)
        ]

        recommended_courses.append({
            "skill": skill,
            "courses": courses
        })
    return {"recommended_courses": recommended_courses}

def course_validation_agent(state: ResumeAnalyzerState):
    missing_skills = state.get("missing_skills", [])
    recommended_courses = state.get("recommended_courses", [])
    covered_skills = [
        normalize_skill(item["skill"])
        for item in recommended_courses
        if item.get("skill") and item.get("courses")
    ]
    if all(normalize_skill(skill) in covered_skills for skill in missing_skills):
        return {"validation_status": "proceed"}
    return {"validation_status": "retry"}
 

def bump_retry(state: ResumeAnalyzerState):
    return {"retries": state.get("retries", 0) + 1} 

MAX_RETRIES = 2
def route_after_validation(state: ResumeAnalyzerState):
    if (
        state["validation_status"] == "retry"
        and state.get("retries", 0) < MAX_RETRIES
    ):
        return "bump_retry"
    return "report_generator"




class AnalysisOutput(BaseModel):
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

def analysis_agent(state: ResumeAnalyzerState):
    structured_llm = require_llm().with_structured_output(AnalysisOutput)
    prompt = f"""
    You are an expert ATS resume reviewer.
    Analyze the resume against the job requirements.
    Resume Information: 

    Skills:
    {state.get("skills", [])} 

    Experience:
    {state.get("experience", [])} 

    Education:
    {state.get("education", [])} 

    Certifications:
    {state.get("certifications", [])} 

    Projects:
    {state.get("projects", [])} 

    Job Requirements:

    Required Skills:
    {state.get("required_skills", [])} 

    Preferred Skills:
    {state.get("preferred_skills", [])}

    Required Experience:
    {state.get("required_experience_years", 0)} years 

    Matching Information:
    Matched Skills:
    {state.get("matched_skills", [])} 

    Missing Skills:
    {state.get("missing_skills", [])} 

    Evaluate:
    1. Technical skill alignment
    2. Relevant certifications
    3. Project relevance
    4. Experience relevance
    5. Overall suitability
    """ 

    response = structured_llm.invoke(
        [HumanMessage(content=prompt)]
    )

    return {
        "strengths": response.strengths,
        "weaknesses": response.weaknesses,
        "recommendations": response.recommendations
    }
 

def report_generator_agent(state: ResumeAnalyzerState):
    prompt = f"""
    You are an ATS resume reviewer.
    Create a concise professional report (maximum 250 words).
    Candidate Information:
    Name: {state.get("candidate_name", "")}

    Resume Skills:
    {state.get("skills", [])} 

    Job Requirements:
    {state.get("required_skills", [])} 

    Match Results:
    Matched Skills: {state.get("matched_skills", [])}
    Missing Skills: {state.get("missing_skills", [])} 

    Analysis:
    Strengths: {state.get("strengths", [])}
    Weaknesses: {state.get("weaknesses", [])}
    Recommendations: {state.get("recommendations", [])}
    Learning Resources:
    {state.get("recommended_courses", [])}

    Write a report with the following sections:
    - Overall Assessment
    - Key Strengths
    - Areas for Improvement
    - Recommended Learning Path

    Keep it short, recruiter-friendly, and actionable.

    """ 

    response = require_llm().invoke(prompt) 
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        ).strip()

    return {
        "final_report": content
    }
 

def build_resume_analyzer_graph():
    workflow = StateGraph(ResumeAnalyzerState)

    # 1. Add all nodes
    workflow.add_node("resume_parser", resume_parser_agent)
    workflow.add_node("job_description_analyzer", job_description_analyzer)
    workflow.add_node("skill_matching", skill_matching_agent)
    workflow.add_node("analysis", analysis_agent)
    workflow.add_node("tavily_search", tavily_search_agent)
    workflow.add_node("course_validation", course_validation_agent)
    workflow.add_node("bump_retry", bump_retry)
    workflow.add_node("report_generator", report_generator_agent) 

    # 2. Initial sequential flow
    workflow.add_edge(START, "resume_parser")
    workflow.add_edge(START, "job_description_analyzer")
    workflow.add_edge("resume_parser", "skill_matching")
    workflow.add_edge("job_description_analyzer", "skill_matching")
    # 3. Fan-out: Execute two branches
    workflow.add_edge("skill_matching", "analysis")
    workflow.add_edge("skill_matching", "tavily_search") 

    # 4. Course validation branch
    workflow.add_edge("tavily_search", "course_validation") 

    # 5. Conditional retry routing
    workflow.add_conditional_edges(
        "course_validation",
        route_after_validation,
        {
            "bump_retry": "bump_retry",
            "report_generator": "report_generator"
        }

    ) 

    # 6. Retry unsuccessful course searches
    workflow.add_edge("bump_retry", "tavily_search")

    # 7. Fan-in: Analysis joins report generation
    workflow.add_edge("analysis", "report_generator")

    # 8. End workflow
    workflow.add_edge("report_generator", END)

    # 9. Compile graph
    return workflow.compile()

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    resume_path = Path(__file__).resolve().with_name("Sample_Resume.pdf")
    resume_text = read_pdf(resume_path)
    initialize_clients()
    app = build_resume_analyzer_graph()

    result = app.invoke({
        "resume_text": resume_text,
        "job_description": """
We are looking for a Generative AI Engineer.

Required Skills:
- Python
- LangChain
- Machine Learning

Preferred Skills:
- CrewAI

Experience: 2+ years
"""
    })

    #print(result["final_report"])

    for key, value in result.items():
        print(f"\n{key}:")
        print(value)


if __name__ == "__main__":
    main()