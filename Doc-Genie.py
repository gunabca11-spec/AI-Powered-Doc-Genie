
# DOC-GENIE PRO - ADVANCED AI DOCUMENTATION SYSTEM

import gradio as gr
import torch
import tempfile
import os
import ast
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


# LOAD IBM GRANITE MODEL (4-bit Optimized)


MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"

print("Loading AI Model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)

model.eval()
torch.set_grad_enabled(False)

print("✅ AI Model Ready!")

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def remove_old_docstring(code):
    if '"""' in code:
        start = code.find('"""')
        end = code.find('"""', start + 3)
        if end != -1:
            return code[:start] + code[end + 3:]
    return code


def extract_functions(code):
    tree = ast.parse(code)
    functions = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions.append(ast.get_source_segment(code, node))
    return functions


# ============================================================
# DOCSTRING GENERATOR
# ============================================================

def generate_docstring(code, style):

    if style == "Google":
        style_instruction = "Generate a Google-style Python docstring."
    else:
        style_instruction = "Generate a NumPy-style Python docstring."

    if ":" in code and "->" in code:
        type_instruction = "Use existing type hints."
    else:
        type_instruction = "Infer parameter and return types."

    prompt = f"""
{style_instruction}
{type_instruction}
Return only the docstring.
No markdown.
Start and end with triple quotes.

Function Code:
{code}
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        temperature=0.2,
        do_sample=False,
        repetition_penalty=1.15
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.replace("```", "").strip()

    parts = response.split('"""')
    if len(parts) >= 3:
        response = '"""' + parts[1] + '"""'

    return response.strip()



# CODE EXPLANATION GENERATOR


def explain_code(code):

    prompt = f"""
Explain this Python code clearly for beginners.
No markdown.

Code:
{code}
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        temperature=0.3
    )

    explanation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return explanation.strip()


# ============================================================
# INSERT DOCSTRING
# ============================================================

def insert_docstring(code, docstring):

    code = remove_old_docstring(code)
    lines = code.split("\n")

    if len(lines) > 1:
        indent = " " * 4
        formatted = indent + docstring.replace("\n", "\n" + indent)
        lines.insert(1, formatted)

    return "\n".join(lines)


# ============================================================
# EXPORT FILES
# ============================================================

def export_pdf(text):
    path = os.path.join(tempfile.gettempdir(), "DocGenie_Report.pdf")
    doc = SimpleDocTemplate(path, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("Doc-Genie AI-Powered Python Function Docstring Generator with AST Analysis", styles["Heading1"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(text.replace("\n", "<br/>"), styles["Normal"]))

    doc.build(elements)
    return path


def export_txt(text):
    path = os.path.join(tempfile.gettempdir(), "DocGenie_Report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path



# MAIN PROCESS FUNCTION


def process(code, style, file):

    if file is not None:
        code = file.read().decode("utf-8")

    if not code.strip():
        return "⚠ Provide valid Python code.", "", None, None

    functions = extract_functions(code)

    documented_code = code

    for func in functions:
        doc = generate_docstring(func, style)
        updated = insert_docstring(func, doc)
        documented_code = documented_code.replace(func, updated)

    explanation = explain_code(code)

    pdf = export_pdf(documented_code)
    txt = export_txt(documented_code)

    return documented_code, explanation, pdf, txt



# UI DESIGN


custom_css = """
body {background-color:#0f172a;}
textarea {font-family:monospace;}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as app:

    gr.Markdown("# 🚀 Doc-Genie")
    gr.Markdown("### AI-Powered Professional Python Function Docstring Generator with AST Analysis")

    with gr.Row():
        style_dropdown = gr.Dropdown(
            choices=["NumPy", "Google"],
            value="NumPy",
            label="📘 Select Docstring Style"
        )

        file_upload = gr.File(
            file_types=[".py"],
            label="📂 Upload .py File (Optional)"
        )

    code_input = gr.Code(
        label="🧠 Enter Python Code",
        language="python"
    )

    generate_btn = gr.Button("✨ Generate Documentation")

    with gr.Row():
        documented_output = gr.Code(
            label="📄 Documented Code",
            language="python"
        )

        explanation_output = gr.Textbox(
            label="🧠 AI Code Explanation",
            lines=15
        )

    pdf_file = gr.File(label="📥 Download PDF")
    txt_file = gr.File(label="📥 Download TXT")

    generate_btn.click(
        process,
        inputs=[code_input, style_dropdown, file_upload],
        outputs=[documented_output, explanation_output, pdf_file, txt_file],
        show_progress=True
    )

app.launch(share=True)