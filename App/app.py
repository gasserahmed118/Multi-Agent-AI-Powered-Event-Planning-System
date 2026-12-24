
"""
Streamlit UI for the AI-Powered Multi-Agent Event Planning System
"""

import streamlit as st  # type: ignore
import tempfile
import os
from datetime import datetime
from io import BytesIO
from reportlab.lib import colors # type: ignore
from reportlab.lib.pagesizes import letter, A4 # type: ignore
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak # type: ignore
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle # type: ignore
from reportlab.lib.units import inch # type: ignore

from event_planning import (
    load_model,
    generate_event_plan,
    EventPlan,
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Event Planner",
    page_icon="🎯",
    layout="wide",
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🎯 AI-Powered Event Planner</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Plan your event using a multi-agent AI system that generates
    requirements, schedule, budget, resources, tasks, coordination,
    and evaluation.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. LOAD MODEL
# ============================================================

@st.cache_resource
def get_model():
    """Load the model from event_planning.py"""
    tokenizer, model = load_model()
    return tokenizer, model


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ System")

    st.write(
        "The system uses Qwen2.5-7B-Instruct "
        "with GPU 4-bit quantization when available."
    )

    st.divider()

    st.subheader("🤖 Agents")

    st.write("1. 📋 Planner")
    st.write("2. 🕐 Schedule")
    st.write("3. 💰 Budget")
    st.write("4. 📦 Resources")
    st.write("5. ✅ Tasks")
    st.write("6. 🔍 Coordinator")
    st.write("7. ⭐ Evaluator")


# ============================================================
# 6. MODEL INITIALIZATION
# ============================================================

if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False

if not st.session_state.model_loaded:

    with st.spinner(
        "Loading AI model... This may take a moment."
    ):

        try:

            tokenizer, model = get_model()

            st.session_state.tokenizer = tokenizer
            st.session_state.model = model
            st.session_state.model_loaded = True

        except Exception as e:

            st.error(
                "Failed to load the AI model."
            )

            st.exception(e)

            st.stop()


tokenizer = st.session_state.tokenizer
model = st.session_state.model


# ============================================================
# 7. PDF GENERATION FUNCTION
# ============================================================

def create_pdf_report(plan: EventPlan) -> BytesIO:
    """Generate a professional PDF report from the event plan"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        alignment=1  # Center
    )
    
    subtitle_style = ParagraphStyle(
        'CustomSubtitle',
        parent=styles['Normal'],
        fontSize=14,
        textColor=colors.HexColor('#7f8c8d'),
        spaceAfter=20,
        alignment=1
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2980b9'),
        spaceAfter=8,
        spaceBefore=12
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubheading',
        parent=styles['Heading3'],
        fontSize=13,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=6,
        spaceBefore=8
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=4
    )
    
    story = []
    
    # ========================================================
    # Title Section
    # ========================================================
    
    story.append(Paragraph(f"Event Plan: {plan.requirements.event_type}", title_style))
    story.append(Paragraph(f"Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#2980b9')))
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Overview Section
    # ========================================================
    
    story.append(Paragraph("Event Overview", heading_style))
    
    overview_data = [
        ["Attendees", str(plan.requirements.num_attendees)],
        ["Duration", f"{plan.requirements.duration_hours} hours"],
        ["Budget", f"${plan.requirements.budget:,.2f}"],
        ["Overall Score", f"{plan.evaluation.overall_score:.1f}/10"],
    ]
    
    overview_table = Table(overview_data, colWidths=[2*inch, 3*inch])
    overview_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8f9fa')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#2c3e50')),
        ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('SPAN', (0, 0), (-1, 0)),
        ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
    ]))
    story.append(overview_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Requirements Section
    # ========================================================
    
    story.append(Paragraph("Event Requirements", heading_style))
    
    story.append(Paragraph(f"<b>Event Type:</b> {plan.requirements.event_type}", normal_style))
    
    # Key Requirements
    story.append(Paragraph("<b>Key Requirements:</b>", subheading_style))
    for req in plan.requirements.key_requirements:
        story.append(Paragraph(f"• {req}", normal_style))
    
    # Required Subtasks
    story.append(Paragraph("<b>Required Subtasks:</b>", subheading_style))
    for task in plan.requirements.required_subtasks:
        story.append(Paragraph(f"• {task}", normal_style))
    
    story.append(Spacer(1, 0.1*inch))
    
    # ========================================================
    # Schedule Section
    # ========================================================
    
    story.append(Paragraph("Event Schedule", heading_style))
    
    schedule_data = [["Start", "End", "Activity", "Notes"]]
    for item in plan.schedule.items:
        # Wrap long text in Paragraph for proper wrapping
        schedule_data.append([
            Paragraph(item.start_time, normal_style),
            Paragraph(item.end_time, normal_style),
            Paragraph(item.activity, normal_style),
            Paragraph(item.notes or "", normal_style)
        ])
    
    schedule_table = Table(schedule_data, colWidths=[0.7*inch, 0.7*inch, 2.5*inch, 1.6*inch])
    schedule_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffffff')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))
    story.append(schedule_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Budget Section - FIXED: Better column widths
    # ========================================================
    
    story.append(Paragraph("Budget Breakdown", heading_style))
    
    # Use Paragraph for justification text to enable wrapping
    budget_data = [["Category", "Amount", "Justification"]]
    for line in plan.budget.lines:
        budget_data.append([
            Paragraph(line.category.title(), normal_style),
            Paragraph(f"${line.amount:,.2f}", normal_style),
            Paragraph(line.justification, normal_style)
        ])
    budget_data.append([
        Paragraph("TOTAL", normal_style),
        Paragraph(f"${plan.budget.total_estimated:,.2f}", normal_style),
        Paragraph("", normal_style)
    ])
    
    budget_table = Table(budget_data, colWidths=[1.2*inch, 1*inch, 3.5*inch])
    budget_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffffff')),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('ALIGN', (1, -1), (1, -1), 'RIGHT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))
    story.append(budget_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Resources Section - FIXED: Better column widths
    # ========================================================
    
    story.append(Paragraph("Required Resources", heading_style))
    
    resources_data = [["Resource", "Category", "Quantity", "Notes"]]
    for resource in plan.resources.items:
        resources_data.append([
            Paragraph(resource.name, normal_style),
            Paragraph(resource.category.title(), normal_style),
            Paragraph(str(resource.quantity), normal_style),
            Paragraph(resource.notes or "", normal_style)
        ])
    
    resources_table = Table(resources_data, colWidths=[2*inch, 1.2*inch, 0.7*inch, 1.6*inch])
    resources_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffffff')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))
    story.append(resources_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Tasks Section
    # ========================================================
    
    story.append(Paragraph("Task Checklist", heading_style))
    
    tasks_data = [["Phase", "Priority", "Task", "Due Date"]]
    for task in plan.tasks.tasks:
        tasks_data.append([
            Paragraph(task.phase.title(), normal_style),
            Paragraph(task.priority.upper(), normal_style),
            Paragraph(task.title, normal_style),
            Paragraph(task.due or "", normal_style)
        ])
    
    tasks_table = Table(tasks_data, colWidths=[1*inch, 0.8*inch, 2.7*inch, 1*inch])
    tasks_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffffff')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))
    story.append(tasks_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Evaluation Section
    # ========================================================
    
    story.append(Paragraph("Evaluation Report", heading_style))
    
    eval_data = [
        ["Metric", "Score"],
        ["Requirement Coverage", f"{plan.evaluation.requirement_coverage_score:.1f}/10"],
        ["Budget Feasibility", f"{plan.evaluation.budget_feasibility_score:.1f}/10"],
        ["Schedule Consistency", f"{plan.evaluation.schedule_consistency_score:.1f}/10"],
        ["Resource Sufficiency", f"{plan.evaluation.resource_sufficiency_score:.1f}/10"],
        ["Overall Score", f"{plan.evaluation.overall_score:.1f}/10"],
    ]
    
    eval_table = Table(eval_data, colWidths=[3*inch, 2*inch])
    eval_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2980b9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e0e0e0')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffffff')),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(eval_table)
    story.append(Spacer(1, 0.2*inch))
    
    # ========================================================
    # Issues & Recommendations
    # ========================================================
    
    if plan.evaluation.identified_issues:
        story.append(Paragraph("Identified Issues", heading_style))
        for issue in plan.evaluation.identified_issues:
            story.append(Paragraph(f"• {issue}", normal_style))
        story.append(Spacer(1, 0.1*inch))
    
    if plan.evaluation.recommendations:
        story.append(Paragraph("Recommendations", heading_style))
        for rec in plan.evaluation.recommendations:
            story.append(Paragraph(f"• {rec}", normal_style))
        story.append(Spacer(1, 0.1*inch))
    
    # ========================================================
    # Coordinator Report
    # ========================================================
    
    story.append(Paragraph("Coordination Report", heading_style))
    
    coord_status = "✅ Consistent" if plan.coordination.is_consistent else "❌ Issues Found"
    story.append(Paragraph(f"Status: {coord_status}", normal_style))
    
    if plan.coordination.issues_found:
        for issue in plan.coordination.issues_found:
            story.append(Paragraph(f"{issue.area.title()}: {issue.description}", normal_style))
            story.append(Paragraph(f"Resolution: {issue.resolution}", normal_style))
    else:
        story.append(Paragraph("No coordination issues were detected.", normal_style))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer

# ============================================================
# 8. EVENT REQUEST
# ============================================================

st.markdown(
    '<div class="section-title">📝 Event Requirements</div>',
    unsafe_allow_html=True,
)

user_request = st.text_area(
    "Describe your event",
    height=180,
    placeholder=(
        "Example:\n"
        "I need to plan a 1-day tech workshop for 50 "
        "university students, budget of $2000, 6 hours long. "
        "It should include a hands-on coding session, "
        "a networking break, and certificates."
    ),
)


# ============================================================
# 9. PDF UPLOAD
# ============================================================

uploaded_pdf = st.file_uploader(
    "📄 Upload a supporting PDF (optional)",
    type=["pdf"],
    help=(
        "You can upload a document containing additional "
        "event information."
    ),
)


# ============================================================
# 10. GENERATE BUTTON
# ============================================================

generate_button = st.button(
    "🚀 Generate Event Plan",
    type="primary",
    use_container_width=True,
)


# ============================================================
# 11. GENERATE EVENT PLAN
# ============================================================

if generate_button:

    if not user_request.strip():

        st.warning(
            "Please describe your event first."
        )

        st.stop()

    # --------------------------------------------------------
    # Save uploaded PDF temporarily
    # --------------------------------------------------------

    pdf_path = None

    if uploaded_pdf is not None:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
        ) as tmp:

            tmp.write(
                uploaded_pdf.getbuffer()
            )

            pdf_path = tmp.name

    # --------------------------------------------------------
    # Run pipeline
    # --------------------------------------------------------

    progress = st.progress(0)

    status = st.empty()

    try:

        status.info(
            "🤖 Running the 7-agent event planning system..."
        )

        progress.progress(10)

        plan = generate_event_plan(
            user_request=user_request,
            tokenizer=tokenizer,
            model=model,
            pdf_path=pdf_path,
        )

        progress.progress(100)

        status.success(
            "✅ Event plan generated successfully!"
        )

        st.session_state.plan = plan

        # Clean up temp file
        if pdf_path and os.path.exists(pdf_path):
            os.unlink(pdf_path)

    except Exception as e:

        progress.empty()

        status.error(
            "❌ Failed to generate the event plan."
        )

        st.exception(e)
        
        # Clean up temp file
        if pdf_path and os.path.exists(pdf_path):
            os.unlink(pdf_path)


# ============================================================
# 12. DISPLAY RESULT
# ============================================================

if "plan" in st.session_state:

    plan = st.session_state.plan

    st.divider()

    st.header(
        f"🎯 {plan.requirements.event_type}"
    )

    # ========================================================
    # Overview
    # ========================================================

    st.subheader("📋 Event Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Attendees",
            plan.requirements.num_attendees,
        )

    with col2:

        st.metric(
            "Duration",
            f"{plan.requirements.duration_hours} h",
        )

    with col3:

        st.metric(
            "Budget",
            f"${plan.requirements.budget:,.2f}",
        )

    with col4:

        st.metric(
            "Overall Score",
            f"{plan.evaluation.overall_score:.1f}/10",
        )


    # ========================================================
    # Export PDF Button
    # ========================================================

    st.divider()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        pdf_buffer = create_pdf_report(plan)
        st.download_button(
            label="📥 Download PDF Report",
            data=pdf_buffer,
            file_name=f"event_plan_{plan.requirements.event_type.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.divider()

    # ========================================================
    # Requirements
    # ========================================================

    with st.expander(
        "📋 Event Requirements",
        expanded=True,
    ):

        st.write(
            "**Event Type:**",
            plan.requirements.event_type,
        )

        st.write(
            "**Key Requirements:**"
        )

        for requirement in (
            plan.requirements.key_requirements
        ):

            st.write(
                f"- {requirement}"
            )

        st.write(
            "**Required Subtasks:**"
        )

        for task in (
            plan.requirements.required_subtasks
        ):

            st.write(
                f"- {task}"
            )


    # ========================================================
    # Schedule
    # ========================================================

    st.subheader("🕐 Schedule")

    schedule_data = []

    for item in plan.schedule.items:

        schedule_data.append(
            {
                "Start": item.start_time,
                "End": item.end_time,
                "Activity": item.activity,
                "Notes": item.notes,
            }
        )

    st.dataframe(
        schedule_data,
        use_container_width=True,
        hide_index=True,
    )


    # ========================================================
    # Budget
    # ========================================================

    st.subheader("💰 Budget")

    budget_data = []

    for line in plan.budget.lines:

        budget_data.append(
            {
                "Category": line.category,
                "Amount": f"${line.amount:,.2f}",
                "Justification": line.justification,
            }
        )

    st.dataframe(
        budget_data,
        use_container_width=True,
        hide_index=True,
    )

    st.metric(
        "Total Estimated Cost",
        f"${plan.budget.total_estimated:,.2f}",
    )


    # ========================================================
    # Resources
    # ========================================================

    st.subheader("📦 Resources")

    resource_data = []

    for resource in plan.resources.items:

        resource_data.append(
            {
                "Resource": resource.name,
                "Category": resource.category,
                "Quantity": resource.quantity,
                "Notes": resource.notes,
            }
        )

    st.dataframe(
        resource_data,
        use_container_width=True,
        hide_index=True,
    )


    # ========================================================
    # Tasks
    # ========================================================

    st.subheader("✅ Task Checklist")

    for task in plan.tasks.tasks:

        if task.priority == "high":

            icon = "🔴"

        elif task.priority == "medium":

            icon = "🟡"

        else:

            icon = "🟢"

        st.write(
            f"{icon} **{task.title}** "
            f"— `{task.phase}` "
            f"— `{task.priority}`"
        )

        if task.due:

            st.caption(
                f"Due: {task.due}"
            )


    # ========================================================
    # Coordinator
    # ========================================================

    st.subheader("🔍 Coordination")

    if plan.coordination.is_consistent:

        st.success(
            "✅ The event plan is consistent."
        )

    else:

        st.warning(
            "⚠️ The coordinator detected issues."
        )


    if plan.coordination.issues_found:

        for issue in (
            plan.coordination.issues_found
        ):

            with st.expander(
                f"⚠️ {issue.area}"
            ):

                st.write(
                    f"**Issue:** "
                    f"{issue.description}"
                )

                st.write(
                    f"**Resolution:** "
                    f"{issue.resolution}"
                )

    else:

        st.info(
            "No coordination issues were detected."
        )


    # ========================================================
    # Evaluation
    # ========================================================

    st.subheader("⭐ Evaluation")

    evaluation = plan.evaluation

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Requirement Coverage",
            f"{evaluation.requirement_coverage_score:.1f}/10",
        )

        st.metric(
            "Budget Feasibility",
            f"{evaluation.budget_feasibility_score:.1f}/10",
        )

    with col2:

        st.metric(
            "Schedule Consistency",
            f"{evaluation.schedule_consistency_score:.1f}/10",
        )

        st.metric(
            "Resource Sufficiency",
            f"{evaluation.resource_sufficiency_score:.1f}/10",
        )


    st.metric(
        "🏆 Overall Score",
        f"{evaluation.overall_score:.1f}/10",
    )


    # ========================================================
    # Issues & Recommendations
    # ========================================================

    if evaluation.identified_issues:

        st.subheader(
            "⚠️ Identified Issues"
        )

        for issue in (
            evaluation.identified_issues
        ):

            st.warning(issue)


    if evaluation.recommendations:

        st.subheader(
            "💡 Recommendations"
        )

        for recommendation in (
            evaluation.recommendations
        ):

            st.info(
                recommendation
            )
