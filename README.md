# 🎯 AI-Powered Multi-Agent Event Planning System

An LLM-powered multi-agent system that transforms natural-language event requirements into complete, structured, and validated event plans.

The system uses seven specialized AI agents working together to generate event schedules, budget allocations, resource requirements, and task checklists, followed by coordination and evaluation.

## 🚀 Project Overview

Users describe their event requirements, including:
- Event type and number of attendees.
- Available budget.
- Event duration.
- Specific requirements and preferences.

The system processes these requirements through a multi-agent pipeline and generates a complete event plan with feasibility checks and actionable recommendations.

Users can also upload supporting PDF documents containing additional event information.

## 🤖 Multi-Agent Architecture

The system consists of seven specialized agents:

| Agent | Responsibility |
|---|---|
| Planner Agent | Extracts and structures event requirements. |
| Schedule Agent | Generates a chronological event timetable. |
| Budget Agent | Allocates expenses within the available budget. |
| Resource Agent | Identifies required equipment, staff, and materials. |
| Task Management Agent | Creates prioritized before, during, and after-event tasks. |
| Coordinator Agent | Detects inconsistencies and cross-agent conflicts. |
| Evaluator Agent | Scores the final plan and provides recommendations. |

### System Workflow

1. User submits event requirements and optional PDF documents.
2. Planner Agent extracts structured requirements.
3. Specialized agents generate the schedule, budget, resources, and tasks.
4. Deterministic guardrails validate generated outputs.
5. Coordinator Agent checks consistency across the generated plans.
6. Evaluator Agent assesses the final result.
7. The complete event plan is displayed and exported as a PDF report.

## 🛠️ Technologies & Tools

- **Programming:** Python
- **LLM:** Qwen2.5-7B-Instruct
- **AI Engineering:** Multi-Agent Systems, LLM Orchestration, Prompt Engineering
- **Structured Outputs:** Pydantic, JSON Validation, Retry Mechanisms
- **Model Optimization:** 4-bit NF4 Quantization, BitsAndBytes
- **Document Processing:** PyPDF
- **Application:** Streamlit
- **PDF Generation:** ReportLab
- **Deep Learning:** PyTorch, Hugging Face Transformers

## ⭐ Key Features

- **Multi-Agent Collaboration:** Seven specialized agents cooperate to generate comprehensive event plans.
- **Structured LLM Outputs:** Pydantic schemas enforce consistent and validated JSON responses.
- **Error Recovery:** Automatic retries with validation-error feedback improve output reliability.
- **Deterministic Guardrails:** Python-based validation checks budget calculations, schedule overlaps, and resource constraints independently of the LLM.
- **Cross-Agent Coordination:** Detects inconsistencies between different agents' outputs.
- **PDF Integration:** Extracts information from uploaded documents to support event planning.
- **Model Optimization:** Supports GPU-based 4-bit NF4 quantization with CPU fallback.
- **Evaluation:** Generates quality scores, identifies issues, and provides recommendations.
- **PDF Reporting:** Exports the complete event plan into a downloadable report.

## 🖥️ Application

The project includes a Streamlit interface where users can submit event requirements, upload supporting documents, review generated plans, and download professional PDF reports.

## 📂 Project Structure

```text
AI-Multi-Agent-Event-Planner/
│
├── event_planning code.ipynb   # Development and experimentation
├── event_planning.py           # Multi-agent backend and orchestration
├── app.py                      # Streamlit application
├── requirements.txt             # Project dependencies
└── README.md
```

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Multi-Agent-Event-Planner
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run app.py
```

### 4. Generate an Event Plan

- Describe your event requirements.
- Optionally upload a supporting PDF.
- Click **Generate Event Plan**.
- Review the generated schedule, budget, resources, and tasks.
- Download the complete PDF report.

## 🧠 Engineering Highlights

This project focuses on combining LLM capabilities with traditional software engineering techniques to improve the reliability of AI-generated outputs.

Key engineering concepts include:

- Modular agent architecture.
- Sequential agent orchestration.
- Schema-driven structured generation.
- Validation-aware retry mechanisms.
- Deterministic constraint checking.
- Cross-agent consistency evaluation.
- GPU memory optimization.

## 🔮 Future Improvements

- Integrate vector databases for advanced document retrieval.
- Implement agent communication and dynamic task delegation.
- Add human-in-the-loop approval workflows.
- Introduce automated evaluation and benchmarking.
- Improve scheduling and budget validation with more advanced constraints.

---

**Developed as an AI Engineering project exploring reliable LLM applications and collaborative multi-agent architectures.**
