ProofPath AI

Intelligent Claim Dependency, Evidence Lineage and Contradiction Detection Platform

ProofPath AI is a Python-based evidence analysis platform designed to examine claims, identify related evidence, highlight possible contradictions, and visualize relationships between claims and supporting documents.

The platform aims to make evidence analysis more structured, transparent, and understandable through an interactive web dashboard.

---

1. Project Overview

In today's digital world, large amounts of information are published through research papers, articles, reports, and online documents. Understanding whether individual claims are supported by available evidence can be challenging.

ProofPath AI addresses this challenge by providing an integrated platform that:

- Extracts candidate claims from submitted text.
- Searches for related evidence in uploaded documents.
- Identifies possible supporting and contradicting evidence.
- Highlights claims with insufficient or missing evidence.
- Creates a visual relationship graph between claims.
- Generates an analysis report for further review.

The goal is to help users understand not only what a document claims, but also what evidence is available for those claims.

2. Problem Statement

Traditional document-reading methods require users to manually compare claims with multiple sources. This process can be time-consuming and may make it difficult to identify conflicting information, missing evidence, and relationships between claims.

There is a need for an intelligent and explainable evidence analysis platform that can organize claims, connect them with relevant evidence, and highlight areas requiring human verification.

Proposed Solution: ProofPath AI provides an automated first-pass analysis system using natural language processing techniques, text similarity analysis, and graph-based visualization.

3. Key Features

- Claim Extraction: Identifies candidate factual claims from submitted articles and text.
- Evidence Matching: Uses TF-IDF and cosine similarity to find relevant passages in evidence documents.
- Contradiction Indicators: Uses simple polarity-based heuristics to flag potentially contradictory evidence.
- Evidence Gap Identification: Highlights claims for which sufficiently similar evidence was not found.
- Claim Dependency Graph: Visualizes relationships between claims using shared keywords.
- Source Reliability Indicators: Provides heuristic source indicators based on available document information.
- Document Processing: Supports PDF, TXT, and Markdown evidence files.
- Interactive Dashboard: Provides a browser-based interface for submitting text and reviewing analysis.
- Report Export: Allows users to download analysis results in JSON format.

4. Technology Stack

Technology| Purpose
Python| Core application logic
FastAPI| Backend and API development
Uvicorn| Local application server
PyMuPDF| PDF text extraction
Scikit-learn| TF-IDF and text similarity
NumPy| Numerical operations
NetworkX| Graph-related processing
HTML, CSS, JavaScript| Frontend dashboard
SVG| Claim relationship visualization

5. Installation and Execution

Prerequisites

- Python 3.10–3.12 recommended
- Internet connection for initial package installation
- Google Chrome or another modern browser

Step 1: Clone the repository

git clone https://github.com/veluweb/ProofPath-AI.git

Step 2: Open the project folder

cd ProofPath-AI

Step 3: Install dependencies

python -m pip install -r requirements.txt

Step 4: Run the application

python ProofPath_AI_Single_File.py

Step 5: Open the dashboard

Open your browser and visit:

http://127.0.0.1:8000

The ProofPath AI dashboard should now be accessible locally.

6. Screenshots

Screenshots of the application will be added here as the project interface and features are demonstrated.

Suggested screenshots:

Screenshot| Description
Dashboard| Main ProofPath AI interface
Document Input| Article and evidence submission
Evidence Analysis| Claim and evidence matching results
Relationship Graph| Visual claim dependency graph
Analysis Report| Exported JSON analysis results

To display screenshots, upload image files into a "screenshots" folder in this repository and use Markdown image links.

Example:

![ProofPath AI Dashboard](screenshots/dashboard.png)

7. Future Enhancements

The following improvements are planned for future versions:

- Integration of transformer-based semantic embeddings.
- Advanced Natural Language Inference (NLI) for improved contradiction analysis.
- More accurate claim dependency and relationship detection.
- Evidence provenance tracking with document-level references.
- Source verification and citation metadata extraction.
- Confidence calibration and uncertainty estimation.
- Persistent database storage and user authentication.
- Advanced interactive evidence graph exploration.
- Evaluation using benchmark datasets and human-reviewed examples.
- Multi-document analysis and improved report generation.

8. Limitations

The current version is an experimental MVP.

- Text similarity does not prove that a claim is true.
- Contradiction indicators are heuristic and require human verification.
- Source reliability indicators are not independent source-authenticity checks.
- Claim relationships are based on shared terms, not verified logical or causal dependencies.
- The platform should not be used as an authoritative fact-checking system.

ProofPath AI is intended to assist evidence review, not replace expert judgment or independent verification.

9. Author

Velmurugan D
Founder – VeKnova Technologies
First-Year Engineering Student – Electronics and Communication Engineering
M. Kumarasamy College of Engineering, Karur, Tamil Nadu, India

- GitHub: https://github.com/veluweb
- Project Repository: https://github.com/veluweb/ProofPath-AI

10. Acknowledgements

I would like to acknowledge the open-source developer community and the creators and maintainers of Python, FastAPI, Scikit-learn, PyMuPDF, NetworkX, NumPy, and other technologies used in this project.

Special thanks to everyone who supports learning, experimentation, and innovation in Artificial Intelligence and software development.

---

ProofPath AI – Making Evidence Connections Visible.

Developed as an independent software innovation project under VeKnova Technologies.
