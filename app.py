import streamlit as st
import pandas as pd
import pdfplumber
import docx
import json
from openai import OpenAI

# --- Access secrets from Streamlit ---
api_key = st.secrets["OPENAI_API_KEY"]

# --- Initialize OpenAI client ---
client = OpenAI(api_key=api_key)

# --- Streamlit setup ---
st.set_page_config(page_title="📦 Customer Order Extractor", layout="wide")
st.title("📦 Customer Order Extractor")

# Step 1: File upload
uploaded_file = st.file_uploader("Upload a file (PDF, Word, or Excel)", type=["pdf", "docx", "xlsx"])

# Step 2: Function to extract text from uploaded file
def extract_text(file):
    text = ""
    if file.name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif file.name.endswith(".docx"):
        doc = docx.Document(file)
        text = "\n".join(p.text for p in doc.paragraphs)
    elif file.name.endswith(".xlsx"):
        df = pd.read_excel(file)
        text = df.to_csv(index=False)
    return text.strip()

# Step 3: Main logic
if uploaded_file:
    text = extract_text(uploaded_file)
    if not text:
        st.error("❌ Could not extract text from file. Try another format.")
        st.stop()

    st.info("File uploaded successfully. Extracting order information...")

    # --- Define prompt for LLM ---
    prompt = f"""
    You are an expert order data extractor.
    Extract all customer order records from the text below.
    Return ONLY a valid JSON object in this exact format:

    {{
      "orders": [
        {{
          "Company": "string",
          "Order Date": "string",
          "Ship Date": "string",
          "Product": "string",
          "Quantity": "string"
        }}
      ]
    }}

    If any field cannot be found, leave it as an empty string ("").
    Text:
    {text}
    """

    # --- Call GPT-4o-mini ---
    with st.spinner("Analyzing document with AI..."):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a strict JSON generator. Output only valid JSON, no explanations."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

    # --- Get and clean raw model output ---
    content = response.choices[0].message.content.strip()

    # Strip ```json fences if the model adds them
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    # --- Parse JSON safely ---
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        st.error("⚠️ Model did not return valid JSON. Raw output:")
        st.code(content)
        st.stop()

    # Step 4: Validate output
    if "orders" not in data or not data["orders"]:
        st.error("⚠️ No order data found in the document.")
        st.stop()

    required_fields = ["Company", "Order Date", "Ship Date", "Product", "Quantity"]
    missing_info = []

    for i, order in enumerate(data["orders"], start=1):
        for field in required_fields:
            if not order.get(field):
                missing_info.append(f"Order #{i} → Missing {field}")

    # Step 5: Notify or show results
    if missing_info:
        st.error("⚠️ Missing important information detected:")
        for msg in missing_info:
            st.write("- " + msg)
        st.stop()  # Stop app flow until user fixes file
    else:
        st.success("✅ All required information extracted successfully!")

        df = pd.DataFrame(data["orders"])
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", csv, "orders.csv", "text/csv")
