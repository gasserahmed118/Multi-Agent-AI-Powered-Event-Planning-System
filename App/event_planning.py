
"""
AI-Powered Multi-Agent Event Planning System

This module contains:
- PDF text extraction
- Qwen model loading
- Pydantic schemas
- Structured JSON generation
- 7 specialized agents
- Deterministic guardrails
- End-to-end orchestration

Designed to be imported by a Streamlit application.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import json
import re
import gc

from datetime import datetime, timedelta
from typing import List, Optional, Literal

import torch # type: ignore

from pydantic import BaseModel, Field, ValidationError # type: ignore
from pypdf import PdfReader # type: ignore

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_NEW_TOKENS = 800


# ============================================================
# 3. PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(
    pdf_path: str,
    max_chars: int = 4000
) -> str:
    """Extract text from an uploaded PDF."""
    reader = PdfReader(pdf_path)
    full_text = ""

    for page in reader.pages:
        try:
            page_text = page.extract_text()
        except Exception:
            page_text = ""

        if page_text:
            full_text += page_text + "\n"

    full_text = full_text.strip()

    if len(full_text) > max_chars:
        full_text = full_text[:max_chars] + "\n[...document truncated...]"

    return full_text


# ============================================================
# 4. MODEL / GPU UTILITIES
# ============================================================

def get_available_vram_gb() -> float:
    """Returns currently available GPU VRAM in GB. Returns 0 if CUDA is unavailable."""
    if not torch.cuda.is_available():
        return 0.0

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        return free_bytes / (1024 ** 3)
    except Exception:
        return 0.0


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except (StopIteration, Exception):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    """
    Load Qwen2.5-7B-Instruct.

    GPU: Uses 4-bit NF4 quantization when enough VRAM exists.
    CPU: Falls back to float32.
    """
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # GPU + 4-bit
    if torch.cuda.is_available() and get_available_vram_gb() >= 2:
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                quantization_config=bnb_config,
                device_map="auto",
            )

            model.eval()
            return tokenizer, model

        except Exception:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # CPU fallback
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


def cleanup_model(model=None):
    """Optional cleanup function for Streamlit to release GPU memory."""
    if model is not None:
        del model

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 5. PYDANTIC SCHEMAS
# ============================================================

class EventRequirements(BaseModel):
    event_type: str
    num_attendees: int = Field(gt=0)
    budget: float = Field(gt=0)
    duration_hours: float = Field(gt=0)
    key_requirements: List[str]
    required_subtasks: List[str]


class ScheduleItem(BaseModel):
    start_time: str
    end_time: str
    activity: str
    notes: Optional[str] = ""


class SchedulePlan(BaseModel):
    items: List[ScheduleItem]


class BudgetLine(BaseModel):
    category: Literal[
        "venue",
        "food",
        "equipment",
        "marketing",
        "certificates",
        "other"
    ]
    amount: float = Field(ge=0)
    justification: str


class BudgetPlan(BaseModel):
    lines: List[BudgetLine]
    total_estimated: float = Field(ge=0)


class ResourceItem(BaseModel):
    name: str
    category: Literal[
        "equipment",
        "staff",
        "materials",
        "facility",
        "other"
    ]
    quantity: int = Field(gt=0)
    notes: Optional[str] = ""


class ResourcePlan(BaseModel):
    items: List[ResourceItem]


class TaskItem(BaseModel):
    title: str
    phase: Literal["before", "during", "after"]
    priority: Literal["high", "medium", "low"]
    due: Optional[str] = ""


class TaskPlan(BaseModel):
    tasks: List[TaskItem]


class CoordinationIssue(BaseModel):
    area: Literal["schedule", "budget", "resources", "tasks", "cross-agent"]
    description: str
    resolution: str


class CoordinationReport(BaseModel):
    issues_found: List[CoordinationIssue]
    is_consistent: bool


class EvaluationReport(BaseModel):
    requirement_coverage_score: float = Field(ge=0, le=10)
    budget_feasibility_score: float = Field(ge=0, le=10)
    schedule_consistency_score: float = Field(ge=0, le=10)
    resource_sufficiency_score: float = Field(ge=0, le=10)
    overall_score: float = Field(ge=0, le=10)
    identified_issues: List[str]
    recommendations: List[str]


class EventPlan(BaseModel):
    requirements: EventRequirements
    schedule: SchedulePlan
    budget: BudgetPlan
    resources: ResourcePlan
    tasks: TaskPlan
    coordination: CoordinationReport
    evaluation: EvaluationReport


# ============================================================
# 6. JSON EXTRACTION
# ============================================================

def extract_json(text: str) -> str:
    """Extract the first complete JSON object or array from LLM output."""
    if not text:
        return ""

    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    decoder = json.JSONDecoder()

    for i, char in enumerate(text):
        if char not in "{[":
            continue

        try:
            obj, end = decoder.raw_decode(text[i:])
            return text[i:i + end].strip()
        except json.JSONDecodeError:
            continue

    return ""


# ============================================================
# 7. STRUCTURED GENERATION
# ============================================================

def generate_structured(
    system_prompt: str,
    user_prompt: str,
    schema_class,
    tokenizer,
    model,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
):
    """Generate structured JSON and validate it with Pydantic."""
    schema_json = json.dumps(schema_class.model_json_schema(), indent=2)

    instruction = (
        f"{system_prompt}\n\n"
        "OUTPUT RULES:\n"
        "1. Respond with ONLY valid JSON.\n"
        "2. Do NOT use markdown.\n"
        "3. Do NOT provide explanations.\n"
        "4. Return an ACTUAL DATA INSTANCE.\n"
        "5. Do NOT return the JSON schema itself.\n"
        "6. Follow the exact structure of the reference schema.\n"
        "7. If the schema contains an object with an 'items' field, "
        "return an object containing 'items'. Do NOT return the array directly.\n"
        "8. Do not invent fields.\n"
        "9. Do not leave required fields empty or null.\n"
        "10. Numbers must be numbers, not strings.\n"
        "11. Return exactly ONE JSON object.\n\n"
        "REFERENCE SCHEMA:\n"
        f"{schema_json}"
    )

    last_error = None

    for attempt in range(max_retries):
        prompt = user_prompt

        if last_error:
            prompt += (
                "\n\nIMPORTANT:\n"
                "Your previous response was invalid.\n\n"
                "Validation error:\n"
                f"{last_error}\n\n"
                "Fix the error.\n"
                "Return ONLY the corrected JSON data instance.\n"
            )

        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]

        text_input = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        device = get_model_device(model)

        inputs = tokenizer(
            text_input,
            return_tensors="pt",
            truncation=True,
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][input_length:]
        raw_output = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        ).strip()

        try:
            json_str = extract_json(raw_output)

            if not json_str:
                raise ValueError("No valid JSON found in model output.")

            data = json.loads(json_str)

            if isinstance(data, list):
                schema_fields = getattr(schema_class, "model_fields", {})

                if "items" in schema_fields:
                    data = {"items": data}
                elif "tasks" in schema_fields:
                    data = {"tasks": data}
                elif "lines" in schema_fields:
                    data = {"lines": data}
                else:
                    raise ValueError(
                        f"{schema_class.__name__} expects an object, "
                        "but model returned a list."
                    )

            if isinstance(data, dict):
                if "$defs" in data or "properties" in data or "required" in data:
                    last_error = (
                        "You returned the JSON schema instead of actual data. "
                        "Return a filled data instance."
                    )
                    continue

            return schema_class.model_validate(data)

        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            last_error = str(e)

    raise RuntimeError(
        f"Failed to generate valid {schema_class.__name__} "
        f"after {max_retries} attempts.\n"
        f"Last error: {last_error}"
    )


# ============================================================
# 8. TIME PARSING
# ============================================================

def parse_time(time_str: str):
    """Parse common time formats."""
    formats = [
        "%H:%M",
        "%I:%M %p",
        "%I:%M%p",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(time_str.strip(), fmt)
        except ValueError:
            continue

    return None


def schedule_span_hours(schedule: SchedulePlan) -> Optional[float]:
    """Computes the total span of a schedule in hours."""
    parsed = []
    for item in schedule.items:
        start = parse_time(item.start_time)
        end = parse_time(item.end_time)

        if start and end and end > start:
            parsed.append((start, end))

    if not parsed:
        return None

    overall_start = min(p[0] for p in parsed)
    overall_end = max(p[1] for p in parsed)
    return (overall_end - overall_start).total_seconds() / 3600


# ============================================================
# 9. PLANNER AGENT
# ============================================================

def planner_agent(
    user_request: str,
    tokenizer,
    model,
    retrieved_text: str = "",
) -> EventRequirements:
    """Extract event requirements from user input."""
    system_prompt = (
        "You are the Planner Agent in a multi-agent event planning system.\n\n"
        "Your ONLY job is to extract structured requirements from the user's request.\n\n"
        "Do NOT create the event plan yourself.\n\n"
        "Extract:\n"
        "- event type\n"
        "- number of attendees\n"
        "- budget\n"
        "- duration\n"
        "- key requirements\n"
        "- required planning subtasks\n\n"
        "Required subtasks can include:\n"
        "- schedule\n"
        "- budget\n"
        "- resources\n"
        "- tasks\n\n"
        "If supporting PDF information is provided, "
        "use relevant factual information from it."
    )

    user_prompt = f"USER EVENT REQUEST:\n{user_request}"

    if retrieved_text:
        user_prompt += f"\n\nSUPPORTING DOCUMENT:\n{retrieved_text}"

    return generate_structured(
        system_prompt,
        user_prompt,
        EventRequirements,
        tokenizer,
        model,
    )


# ============================================================
# 10. SCHEDULE AGENT
# ============================================================

def schedule_agent(
    req: EventRequirements,
    tokenizer,
    model,
    max_attempts: int = 3,
) -> SchedulePlan:
    """Generates the event timetable."""
    system_prompt = (
        "You are the Schedule Agent.\n\n"
        "Create a detailed chronological event timetable.\n\n"
        "Rules:\n"
        "1. Activities must NOT overlap.\n"
        "2. Start times must be strictly increasing.\n"
        "3. Include appropriate breaks.\n"
        "4. The schedule's TOTAL SPAN (from first activity start to last activity end) "
        "must equal the requested duration as closely as possible.\n"
        "5. Start the event at 09:00 unless the user explicitly specified another start time.\n"
        "6. Include all important activities mentioned in the requirements.\n"
        "7. Return a JSON OBJECT containing an 'items' array. "
        "NEVER return the array directly.\n\n"
        "Correct format:\n"
        '{"items": [{"start_time": "09:00", "end_time": "10:00", '
        '"activity": "Registration", "notes": ""}]}'
    )

    user_prompt = (
        f"Event type: {req.event_type}\n"
        f"Attendees: {req.num_attendees}\n"
        f"Duration: {req.duration_hours} hours\n"
        f"Requirements: {req.key_requirements}\n\n"
        "Generate the complete schedule."
    )

    plan = None

    for attempt in range(max_attempts):
        plan = generate_structured(
            system_prompt,
            user_prompt,
            SchedulePlan,
            tokenizer,
            model,
            max_new_tokens=600,
        )

        span = schedule_span_hours(plan)

        if span is not None and abs(span - req.duration_hours) <= 0.5:
            return plan

        if span is not None:
            direction = "shorten" if span > req.duration_hours else "lengthen"
            user_prompt += (
                f"\n\nYour last attempt spanned {span:.1f}h, but the "
                f"requested duration is {req.duration_hours}h. "
                f"Please {direction} the schedule to match."
            )

    return plan


# ============================================================
# 11. BUDGET AGENT
# ============================================================

def budget_agent(
    req: EventRequirements,
    tokenizer,
    model,
    max_attempts: int = 3,
) -> BudgetPlan:
    """Allocates budget while staying under the user's limit."""
    system_prompt = (
        "You are the Budget Agent.\n\n"
        "Allocate the event budget across:\n"
        "- venue\n"
        "- food\n"
        "- equipment\n"
        "- marketing\n"
        "- certificates\n"
        "- other\n\n"
        "Rules:\n"
        "1. Total expenses MUST NOT exceed the budget.\n"
        "2. total_estimated MUST equal the sum of all amount values.\n"
        "3. Amounts must be realistic for the event scale.\n"
        "4. Amounts must be non-negative."
    )

    user_prompt = (
        f"Event type: {req.event_type}\n"
        f"Attendees: {req.num_attendees}\n"
        f"Maximum budget: {req.budget}\n"
        f"Requirements: {req.key_requirements}\n\n"
        "Create the budget allocation."
    )

    plan = None

    for attempt in range(max_attempts):
        plan = generate_structured(
            system_prompt,
            user_prompt,
            BudgetPlan,
            tokenizer,
            model,
        )

        calculated_total = round(
            sum(line.amount for line in plan.lines),
            2,
        )

        plan.total_estimated = calculated_total

        if calculated_total <= req.budget:
            return plan

        user_prompt += (
            f"\n\nPrevious budget was {calculated_total:.2f}, "
            f"which exceeds the allowed budget of {req.budget:.2f}.\n"
            "Reduce costs and generate a new allocation that fits the budget."
        )

    return plan


# ============================================================
# 12. RESOURCE AGENT
# ============================================================

def resource_agent(
    req: EventRequirements,
    tokenizer,
    model,
) -> ResourcePlan:
    """Determines resources required for the event."""
    system_prompt = (
        "You are the Resource Agent.\n\n"
        "Identify the resources needed to run the event.\n\n"
        "Resource categories:\n"
        "- equipment\n"
        "- staff\n"
        "- materials\n"
        "- facility\n"
        "- other\n\n"
        "Rules:\n"
        "1. Quantities must scale with attendee count.\n"
        "2. Keep the list SHORT: maximum 8 items.\n"
        "3. Group similar resources together.\n"
        "4. Do not create one entry per attendee."
    )

    user_prompt = (
        f"Event type: {req.event_type}\n"
        f"Attendees: {req.num_attendees}\n"
        f"Duration: {req.duration_hours} hours\n"
        f"Requirements: {req.key_requirements}\n\n"
        "List the required resources."
    )

    return generate_structured(
        system_prompt,
        user_prompt,
        ResourcePlan,
        tokenizer,
        model,
    )


# ============================================================
# 13. TASK MANAGEMENT AGENT
# ============================================================

def task_management_agent(
    req: EventRequirements,
    schedule: SchedulePlan,
    tokenizer,
    model,
) -> TaskPlan:
    """Generates before/during/after event tasks."""
    system_prompt = (
        "You are the Task Management Agent.\n\n"
        "Create an actionable organizer checklist.\n\n"
        "Every task must contain:\n"
        "- title\n"
        "- phase (before, during, after)\n"
        "- priority (high, medium, low)\n"
        "- optional due date\n\n"
        "Cover setup, execution, and wrap-up."
    )

    activities = [item.activity for item in schedule.items]

    user_prompt = (
        f"Event type: {req.event_type}\n"
        f"Requirements: {req.key_requirements}\n"
        f"Schedule activities: {activities}\n\n"
        "Generate the complete task checklist."
    )

    return generate_structured(
        system_prompt,
        user_prompt,
        TaskPlan,
        tokenizer,
        model,
    )


# ============================================================
# 14. DETERMINISTIC GUARDRAILS
# ============================================================

def validate_plan_constraints(
    req: EventRequirements,
    schedule: SchedulePlan,
    budget: BudgetPlan,
    resources: ResourcePlan,
) -> List[str]:
    """Deterministic validation independent from the LLM."""
    errors = []

    # Budget validation
    calculated_total = round(
        sum(line.amount for line in budget.lines),
        2,
    )

    if abs(calculated_total - budget.total_estimated) > 0.01:
        errors.append("Budget total does not match the sum of budget items.")

    if calculated_total > req.budget:
        errors.append(
            f"Budget exceeds allowed limit: {calculated_total:.2f} > {req.budget:.2f}"
        )

    # Resource validation
    if len(resources.items) > 8:
        errors.append("Resource plan contains more than 8 resource items.")

    for resource in resources.items:
        if resource.quantity <= 0:
            errors.append(f"Invalid resource quantity: {resource.name}")

    # Schedule validation
    parsed_items = []

    for item in schedule.items:
        start = parse_time(item.start_time)
        end = parse_time(item.end_time)

        if start is None or end is None:
            errors.append(f"Invalid time format: {item.activity}")
            continue

        if end <= start:
            end += timedelta(days=1)

        parsed_items.append((start, end, item.activity))

    # Empty schedule
    if not schedule.items:
        errors.append("Schedule contains no activities.")

    # Empty budget
    if not budget.lines:
        errors.append("Budget contains no expense items.")

    # Empty resources
    if not resources.items:
        errors.append("Resource plan contains no resources.")

    # Schedule duration
    if parsed_items:
        parsed_items.sort(key=lambda x: x[0])

        overall_start = parsed_items[0][0]
        overall_end = max(item[1] for item in parsed_items)

        total_span_hours = (overall_end - overall_start).total_seconds() / 3600

        if total_span_hours > (req.duration_hours + 0.5):
            errors.append(
                f"Schedule spans {total_span_hours:.1f}h, "
                f"exceeding requested duration of {req.duration_hours}h."
            )

    # Schedule overlaps
    for i in range(1, len(parsed_items)):
        previous = parsed_items[i - 1]
        current = parsed_items[i]

        previous_end = previous[1]
        current_start = current[0]

        if current_start < previous_end:
            errors.append(
                f"Schedule overlap detected between '{previous[2]}' and '{current[2]}'."
            )

    return errors


# ============================================================
# 15. COORDINATOR AGENT
# ============================================================

def coordinator_agent(
    req: EventRequirements,
    schedule: SchedulePlan,
    budget: BudgetPlan,
    resources: ResourcePlan,
    tasks: TaskPlan,
    constraint_errors: Optional[List[str]],
    tokenizer,
    model,
) -> CoordinationReport:
    """Cross-checks outputs from all agents."""
    if constraint_errors is None:
        constraint_errors = []

    system_prompt = (
        "You are the Coordinator Agent.\n\n"
        "You do NOT create a new event plan.\n\n"
        "Your job is to cross-check the outputs of the other agents.\n\n"
        "Check:\n"
        "- schedule consistency\n"
        "- budget consistency\n"
        "- resource sufficiency\n"
        "- task coverage\n"
        "- cross-agent conflicts\n\n"
        "IMPORTANT:\n"
        "If deterministic validation issues are provided, "
        "they MUST be reported as issues.\n\n"
        "Set is_consistent to false if ANY real issue exists."
    )

    user_prompt = (
        f"Requirements:\n{req.model_dump()}\n\n"
        f"Schedule:\n{schedule.model_dump()}\n\n"
        f"Budget:\n{budget.model_dump()}\n\n"
        f"Resources:\n{resources.model_dump()}\n\n"
        f"Tasks:\n{tasks.model_dump()}\n\n"
        f"Deterministic validation issues:\n{constraint_errors}\n\n"
        "Cross-check all outputs and report inconsistencies."
    )

    return generate_structured(
        system_prompt,
        user_prompt,
        CoordinationReport,
        tokenizer,
        model,
    )


# ============================================================
# 16. EVALUATOR AGENT
# ============================================================

def evaluator_agent(
    req: EventRequirements,
    schedule: SchedulePlan,
    budget: BudgetPlan,
    resources: ResourcePlan,
    tasks: TaskPlan,
    coordination: CoordinationReport,
    tokenizer,
    model,
) -> EvaluationReport:
    """Evaluates the final event plan."""
    system_prompt = (
        "You are the Evaluation Agent.\n\n"
        "Evaluate the final event plan.\n\n"
        "Score each dimension from 0 to 10:\n"
        "1. Requirement coverage\n"
        "2. Budget feasibility\n"
        "3. Schedule consistency\n"
        "4. Resource sufficiency\n\n"
        "The overall score should be the average of the four scores.\n\n"
        "Identify problems and give actionable recommendations."
    )

    user_prompt = (
        f"Original requirements:\n{req.model_dump()}\n\n"
        f"Budget:\n{budget.model_dump()}\n\n"
        f"Schedule:\n{schedule.model_dump()}\n\n"
        f"Resources:\n{resources.model_dump()}\n\n"
        f"Tasks:\n{tasks.model_dump()}\n\n"
        f"Coordinator findings:\n{coordination.model_dump()}\n\n"
        "Evaluate the complete plan."
    )

    return generate_structured(
        system_prompt,
        user_prompt,
        EvaluationReport,
        tokenizer,
        model,
    )


# ============================================================
# 17. ORCHESTRATOR
# ============================================================

class EventPlanningOrchestrator:
    """Runs the complete 7-agent event planning pipeline."""

    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model

    def run(
        self,
        user_request: str,
        retrieved_text: str = "",
    ) -> EventPlan:
        # Agent 1 — Planner
        requirements = planner_agent(
            user_request,
            self.tokenizer,
            self.model,
            retrieved_text,
        )

        # Agent 2 — Schedule
        schedule = schedule_agent(
            requirements,
            self.tokenizer,
            self.model,
        )

        # Agent 3 — Budget
        budget = budget_agent(
            requirements,
            self.tokenizer,
            self.model,
        )

        # Agent 4 — Resources
        resources = resource_agent(
            requirements,
            self.tokenizer,
            self.model,
        )

        # Agent 5 — Tasks
        tasks = task_management_agent(
            requirements,
            schedule,
            self.tokenizer,
            self.model,
        )

        # Deterministic Guardrails
        constraint_errors = validate_plan_constraints(
            requirements,
            schedule,
            budget,
            resources,
        )

        # Agent 6 — Coordinator
        coordination = coordinator_agent(
            requirements,
            schedule,
            budget,
            resources,
            tasks,
            constraint_errors,
            self.tokenizer,
            self.model,
        )

        # Agent 7 — Evaluator
        evaluation = evaluator_agent(
            requirements,
            schedule,
            budget,
            resources,
            tasks,
            coordination,
            self.tokenizer,
            self.model,
        )

        return EventPlan(
            requirements=requirements,
            schedule=schedule,
            budget=budget,
            resources=resources,
            tasks=tasks,
            coordination=coordination,
            evaluation=evaluation,
        )


# ============================================================
# 18. STREAMLIT-FRIENDLY MAIN FUNCTION
# ============================================================

def generate_event_plan(
    user_request: str,
    tokenizer,
    model,
    pdf_path: Optional[str] = None,
) -> EventPlan:
    """
    Main function intended to be called from Streamlit.

    Parameters
    ----------
    user_request : str
        User's event description.
    tokenizer : HuggingFace tokenizer
    model : HuggingFace model
    pdf_path : Optional[str]
        Uploaded PDF path.

    Returns
    -------
    EventPlan
        Complete structured event plan.
    """
    if not user_request or not user_request.strip():
        raise ValueError("Event request cannot be empty.")

    retrieved_text = ""

    if pdf_path:
        retrieved_text = extract_text_from_pdf(pdf_path)

    orchestrator = EventPlanningOrchestrator(tokenizer, model)

    return orchestrator.run(
        user_request=user_request,
        retrieved_text=retrieved_text,
    )