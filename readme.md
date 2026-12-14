Resume Analyzer using LangGraph
An AI-powered Resume Analyzer that compares a candidate's resume against a job description, identifies skill gaps, recommends learning resources, and generates an ATS-style evaluation report.

Technologies
Python
LangGraph
LangChain
Gemini 2.5 Flash
Tavily Search
PyPDF2
Pydantic
Workflow
flowchart TD

    A[Resume PDF] --> B[read_pdf]

    B --> C[Resume Parser Agent]
    D[Job Description] --> E[JD Analyzer Agent]

    C --> F[Skill Matching Agent]
    E --> F

    F --> G[Analysis Agent]
    F --> H[Tavily Search Agent]

    H --> I[Course Validation]

    I -->|Missing Courses| J[Retry Counter]
    J --> H

    I -->|Validated| K[Report Generator]

    G --> K

    K --> L[Final ATS Report]
Node Summary
Node	Purpose
Resume Parser	Extract candidate details and skills
JD Analyzer	Extract job requirements
Skill Matching	Compare resume against job requirements
Analysis Agent	Generate strengths and weaknesses
Tavily Search	Find learning resources
Course Validation	Verify recommendations
Report Generator	Create final ATS report
Features
Resume PDF Parsing
Structured Resume Extraction
Job Description Analysis
Skill Gap Detection
ATS-Style Evaluation
Learning Resource Recommendations
Final Recruiter-Friendly Report
Future Improvements
Multi-format resume support
Persistent storage
Web UI using Streamlit
Resume ranking across multiple candidates