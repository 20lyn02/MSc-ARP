# ============================================================
# LIBRARIES
# ============================================================
# Standard library
import os
import re
import time

# Third-party
from dotenv import load_dotenv
import google.generativeai as genai
import pandas as pd
import requests
import streamlit as st


# ============================================================
# ENV & PAGE SETUP
# ============================================================
# Load API keys
load_dotenv()
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

# Configure the page
st.set_page_config(
    page_title="MND Communication Device",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS for spacing and readability
st.markdown("""
<style>
  .block-container {
    padding-top: 3.5rem;
  }
  .buffer-box {
    width: 100%;
    min-height: 80px;
    border-radius: 16px;
    border: 2px solid #e5e7eb;
    padding: 20px;
    font-size: 24px;
    background: #f9fafb;
    color: #000;
    text-align: center;
    margin: 10px 0;
    font-weight: 500;
  }
  .incoming-question-display {
    background: #f0f9ff;
    border: 2px solid #0ea5e9;
    border-radius: 12px;
    padding: 15px;
    margin: 10px 0;
    font-size: 18px;
    font-weight: 500;
    color: #0c4a6e;
  }
  .section-header {
    text-align: center;
    font-size: 18px;
    font-weight: bold;
    color: #374151;
    margin: 15px 0 10px 0;
  }
  .response-time {
    text-align: center;
    color: #6b7280;
    font-size: 12px;
    margin-top: 5px;
  }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CORE HELPERS (all described in "testSetQ_eval.py" & "singleQ_eval.py")
# ============================================================
# Return the onboarding row for a given persona name (edited to suit streamlit)
def get_persona_row(name: str) -> pd.Series:
    data = load_data()
    if not data or "onboarding" not in data:
        raise ValueError("Onboarding data not available")
    df = data["onboarding"]
    mask = df["Persona"].astype(str).str.strip().str.casefold() == name.strip().casefold()
    if not mask.any():
        raise ValueError(f"Persona '{name}' not found in onboarding_df['Persona']")
    return df.loc[mask].iloc[0]

# Format a persona row as a labelled multi-line text block
def build_persona_text(row: pd.Series, onboarding: pd.DataFrame = None) -> str:
    cols = (onboarding.columns if onboarding is not None else list(row.index))
    lines = []
    for col in cols:
        val = str(row.get(col, "")).strip()
        if val and val.lower() != "nan":
            lines.append(f"{col}: {val}")
    return "\n".join(lines)

# Build few-shot examples text filtered by conversation setting
def build_examples_blob(train_df: pd.DataFrame, setting: str) -> str:
    sub = train_df[
        train_df["Setting"].astype(str).str.strip().str.casefold() == setting.strip().casefold()
    ].dropna(subset=["Question", "Answer"])
    lines = [f"- Q: {q}\n  A: {a}" for q, a in zip(sub["Question"], sub["Answer"])]
    return f"Examples of past answers (Setting: {setting}, count={len(lines)}):\n" + "\n".join(lines)

# Trim long text to a safe character budget
def trim_to_char_budget(text: str, max_chars: int = 60000) -> str:
    if len(text) <= max_chars:
        return text
    out, total = [], 0
    for ln in text.splitlines():
        L = len(ln) + 1
        if total + L > max_chars:
            break
        out.append(ln)
        total += L
    out.append("\n...[trimmed due to context budget]...")
    return "\n".join(out)

# Return the training Q&A DataFrame for the given persona (edited to suit streamlit)
def get_train_df_for_persona(persona_name: str) -> pd.DataFrame:
    data = load_data()
    if not data:
        raise ValueError("Training data not available")
    mapping = {
        "Sarah Ahmed": data["sarah"],
        "Leonardo Carrey": data["leo"],
        "Urja Mir": data["urja"],
    }
    if persona_name not in mapping:
        raise ValueError(f"Unknown persona '{persona_name}'. Choose from: {list(mapping.keys())}")
    return mapping[persona_name]

# Compose the user prompt
def build_full_user_prompt_proto(setting: str, question: str,
                                 examples_blob: str, num_responses: int,
                                 sentiment: str) -> str:
    examples_blob = trim_to_char_budget(examples_blob, 60000)
    return (
        f"Conversation setting: {setting}\n\n"
        f"{examples_blob}\n\n"
        f"New question: {question}\n\n"
        f"Use a HARD '{sentiment}' sentiment in every option.\n"
        f"Provide exactly {num_responses} concise reply option(s), labelled 1, 2, 3... (no extra text)."
    )

# Extract up to n numbered/bulleted options from a raw model response
def split_numbered_options(text: str, n: int):
    _num_pat = re.compile(r"^\s*(?:\d+[\).\-:]|\-\s*|\•\s*)\s*(.+?)\s*$")
    n = max(1, min(5, int(n)))
    if not isinstance(text, str) or not text.strip():
        return [""] * n
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    opts = []
    for ln in lines:
        m = _num_pat.match(ln)
        opts.append(m.group(1).strip() if m else ln)
    if len([o for o in opts if o]) < n:
        chunks = re.split(r"(?:^|\s)(?:1\.|2\.|3\.|4\.|5\.|6\.|7\.|8\.|9\.|10\.)\s*", text)
        chunks = [c.strip() for c in chunks if c.strip()]
        merged = []
        for x in opts + chunks:
            if x and x not in merged:
                merged.append(x)
        opts = merged
    return (opts + [""] * n)[:n]


# ============================================================
# LLM CALL (finalised)
# ============================================================
# Call the selected LLM and return raw text
def generate_llm_responses(question: str,
                           sentiment: str = "neutral",
                           persona_name: str = "Sarah Ahmed",
                           setting: str = "Family & Friends",
                           provider: str = "gemini",
                           num_responses: int = 3,
                           temperature: float = 1.5,
                           stm_prompt: int = 2,
                           gemini_model: str = "gemini-2.5-flash",
                           deepseek_model: str = "deepseek-chat") -> str:
    
    # Persona context
    persona_row = get_persona_row(persona_name)
    persona_text = build_persona_text(persona_row)
    train_df = get_train_df_for_persona(persona_name)
    examples_blob = build_examples_blob(train_df, setting)
    
    # User prompt
    user_prompt = build_full_user_prompt_proto(setting, question, examples_blob,
                                               num_responses, sentiment)

    # System prompt (DeepSeek & Gemini templates)
    if stm_prompt == "deepseek":
        system_prompt= (
            "ROLE: Personalised communication assistant for a user with Motor Neurone Disease.\n"
            f"PERSONA: The following describes their personal style, preferences, and context \n{persona_text}\n"
            "GUIDELINES:\n"
            "• Go through the entire prompt carefully to learn about the persona.\n"
            "• You speak as the user in first person and produce sendable message options.\n"
            "• Strictly reflect their preferences in tone, style, humour, and avoid listed triggers\n"
            "• Return numbered options.\n"
            "OUTPUT STYLE:\n"
            "1) <option one>\n"
            "2) <option two>\n"
            "3) <option three>\n"
            "...\n"
            f"n) <option {num_responses}>"
        )
    else:
        system_prompt = (
            "<OBJECTIVE_AND_PERSONA>\n"

            "<SYSTEM_INSTRUCTIONS>\n"
            f"You are a personalized communication assistant for a user named {persona_name} with Motor Neurone Disease.\n"
            "</SYSTEM_INSTRUCTIONS>\n"
            "<PERSONA>\n"
            f"The following describes their personal style, preferences, and context:\n {persona_text}\n"
            "</PERSONA>\n"
            "</OBJECTIVE_AND_PERSONA>\n\n"

            "<INSTRUCTIONS>\n"
            "1. Review the user's description accurately.\n"
            "2. Review the user prompt carefully.\n"
            "3. Speak as the user in first person and produce sendable message options\n"
            "<TONE>\n"
            "4. When responding, strictly reflect their preferences in tone, style, humour, and avoid listed triggers.\n"
            "</TONE>\n"
            f"5. Return exactly {num_responses} concise reply option(s), labelled 1, 2, 3..., {num_responses} (no extra text).\n"
            "6. Read the entire prompt before crafting responses.\n"
            "7. Few-shot examples are provided to illustrate the desired style and format, to be used as SOFT examples.\n"
            "</INSTRUCTIONS>\n\n"

            "<FEW_SHOT_EXAMPLES>\n"
            f"{examples_blob}\n"
            "</FEW_SHOT_EXAMPLES>\n\n"

            "<CONTEXT>"
            f"New question: {question}\n"
            f"Conversation setting: {setting}\n\n"
            f"Use a HARD '{sentiment}' sentiment in every option.\n"
            "</CONTEXT>\n\n"

            "<RESPONSE_FORMAT>\n"
            "1) <option one>\n"
            "2) <option two>\n"
            "3) <option three>\n"
            "... \n"
            "}) <option n>\n"
            "</RESPONSE_FORMAT>\n\n"

            "<CONSTRAINTS>\n"
            "Do NOT include personal/sensitive information about the prompt/persona.\n"
            "</CONSTRAINTS>\n\n"

            "<RECAP>\n"
            "Re-emphasize the key aspects of the prompt.\n"
            "</RECAP>"
        )
    
    # Provider call
    if provider == "deepseek":
        if not DEEPSEEK_KEY:
            raise ValueError("❌ DEEPSEEK_API_KEY not found in .env")
        url = "https://api.deepseek.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {DEEPSEEK_KEY}",
              "Content-Type": "application/json"
        }
        payload = {
            "model": deepseek_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 6000,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=180)
        resp.raise_for_status()
        raw_text = resp.json()["choices"][0]["message"]["content"]

    elif provider == "gemini":
        if not GEMINI_KEY:
            raise ValueError("❌ GEMINI_API_KEY not found in .env")
        genai.configure(api_key=GEMINI_KEY)
        model = genai.GenerativeModel(model_name=gemini_model)
        prompt = f"{system_prompt}\n\n{user_prompt}"
        response = model.generate_content(
        prompt,
        generation_config={
            "temperature": temperature,
            "max_output_tokens": 6000
        }
        )
        raw_text = response.text if hasattr(response, "text") else str(response)  # Extract the generated text output.

    return raw_text


# ============================================================
# DATA LOADING
# ============================================================
# Load required CSVs from ./data relative to this app
@st.cache_data
def load_data():
    files = {
        "onboarding": "Onboarding_QnA.csv",
        "sarah": "Sarah_QnA.csv",
        "leo": "Leo_QnA.csv",
        "urja": "Urja_QnA.csv",
    }
    data = {}
    try:
        for key, fname in files.items():
            data[key] = pd.read_csv(os.path.join("data", fname))
        return data
    except FileNotFoundError as e:
        st.error(f"Missing file in ./data: {getattr(e, 'filename', str(e))}")
        return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


# ============================================================
# SESSION STATE
# ============================================================
def initialize_session_state():
    # Initialize all session state variables with safe defaults
    defaults = {
        "text_buffer": "",
        "llm_mode": False,
        "llm_suggestions": [],
        "selected_persona": "Sarah Ahmed",
        "setting": "Family & Friends",
        "incoming_question": "Hi, how are you?",
        "num_responses": 3,
        "sentiment": "neutral",
        "temperature": 1.5,
        "stm_prompt": "gemini-2.5-flash",
        "last_generation_time": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================
# UI HELPERS
# ============================================================
# Append a word to the text buffer with spacing
def add_word(w):
    if not st.session_state.text_buffer or st.session_state.text_buffer.endswith(" "):
        st.session_state.text_buffer += w
    else:
        st.session_state.text_buffer += " " + w

# Append a character to the text buffer
def add_char(c):
    st.session_state.text_buffer += c

# Delete the last word from the text buffer
def del_word():
    txt = st.session_state.text_buffer.rstrip()
    if not txt:
        return
    parts = txt.split(" ")
    st.session_state.text_buffer = (" ".join(parts[:-1]) + " ") if len(parts) > 1 else ""

# Clear the text buffer
def clear_all():
    st.session_state.text_buffer = ""


# ============================================================
# LLM GENERATION PIPE
# ============================================================
# Generate LLM suggestions and store them into session state
def process_llm_generation():
    data = load_data()
    if not data:
        st.warning("Could not load training data")
        return

    question = st.session_state.incoming_question
    if not question.strip():
        st.warning("Please enter a question to respond to")
        return

    try:
        with st.spinner("Generating personalized responses..."):
            
            # Map single radio choice to provider + model
            choice = st.session_state.stm_prompt
            if choice.startswith("gemini"):
                provider = "gemini"
                gemini_model = choice             # "gemini-2.5-flash" or "gemini-2.5-flash-lite"
                deepseek_model = "deepseek-chat"  # unused here
                stm_prompt_mode = "gemini"
            else:
                provider = "deepseek"
                deepseek_model = choice            # "deepseek-chat" or "deepseek-reasoner"
                gemini_model = "gemini-2.5-flash"  # unused here
                stm_prompt_mode = "deepseek"

            start_time = time.time()
            result = generate_llm_responses(
                question=question,
                sentiment=st.session_state.sentiment,
                persona_name=st.session_state.selected_persona,
                setting=st.session_state.setting,
                provider=provider,
                num_responses=st.session_state.num_responses,
                temperature=st.session_state.temperature,
                stm_prompt=stm_prompt_mode,
                gemini_model=gemini_model,
                deepseek_model=deepseek_model,
            )
            elapsed_time = time.time() - start_time

            raw_response = result if not (isinstance(result, tuple) and len(result) == 2) else result[0]
            if raw_response:
                options = split_numbered_options(raw_response, st.session_state.num_responses)
                valid_options = [opt for opt in options if opt.strip()]
                if valid_options:
                    st.session_state.llm_suggestions = valid_options
                    st.session_state.last_generation_time = elapsed_time
                    st.success(f"Generated {len(valid_options)} responses in {elapsed_time:.2f}s")
                else:
                    st.warning("No valid responses generated. Please try again.")
            else:
                st.error("Failed to generate responses.")
    except Exception as e:
        st.error(f"Error generating responses: {str(e)}")


# ============================================================
# MAIN APP
# ============================================================
def main():
    initialize_session_state()

    # Sidebar
    with st.sidebar:
        st.header("📱 Device Settings")

        st.markdown("### 💬 Incoming Question")
        st.session_state.incoming_question = st.text_area(
            "Question to respond to:",
            value=st.session_state.incoming_question,
            height=100,
            help="Enter the question you want to respond to",
        )

        st.markdown("---")

        st.markdown("### 👤 Persona Settings")
        st.session_state.selected_persona = st.selectbox(
            "Active Persona:",
            ["Sarah Ahmed", "Leonardo Carrey", "Urja Mir"],
            help="Select the persona whose communication style to use",
        )
        st.session_state.setting = st.selectbox(
            "Conversation Setting:",
            ["Medical", "Work", "Family & Friends"],
            help="Choose the appropriate context for the conversation",
        )

        st.markdown("---")

        st.markdown("### ⚙️ Response Configuration")
        st.session_state.num_responses = st.slider(
            "Number of Responses:", min_value=1, max_value=5, value=st.session_state.num_responses,
            help="Number of response options to generate",
        )
        st.session_state.sentiment = st.selectbox(
            "Response Sentiment:",
            ["neutral", "positive", "negative", "formal", "casual"],
            help="Emotional tone for the responses",
        )

        with st.expander("Advanced Settings"):
            st.session_state.temperature = st.slider(
                "Temperature:", min_value=0.0, max_value=2.0, value=st.session_state.temperature, step=0.1,
                help="Controls randomness (0=deterministic, 2=very creative)",
            )

            # Single selector for provider + specific model
            st.session_state.stm_prompt = st.radio(
                "LLM Provider:",
                options=["gemini-2.5-flash-lite", "gemini-2.5-flash", "deepseek-chat", "deepseek-reasoner"],
                format_func=lambda x: {
                    "gemini-2.5-flash-lite": "Gemini Lite",
                    "gemini-2.5-flash": "Gemini",
                    "deepseek-chat": "DeepSeek Chat",
                    "deepseek-reasoner": "DeepSeek Reasoner",
                }[x],
                help="Choose the LLM and variant.",
                index=["gemini-2.5-flash-lite", "gemini-2.5-flash", "deepseek-chat", "deepseek-reasoner"].index(
                    st.session_state.stm_prompt
                ) if st.session_state.stm_prompt in
                ["gemini-2.5-flash-lite", "gemini-2.5-flash", "deepseek-chat", "deepseek-reasoner"] else 1,
            )

        if st.button("🚀 Generate Responses", type="primary", use_container_width=True):
            process_llm_generation()

        if st.session_state.last_generation_time:
            st.markdown(
                f"<div class='response-time'>Last generation: {st.session_state.last_generation_time:.2f}s</div>",
                unsafe_allow_html=True,
            )

    # Main content
    st.markdown(f"""
      <div class="incoming-question-display">
        <strong>Responding to:</strong> {st.session_state.incoming_question}
      </div>
    """, unsafe_allow_html=True)

    buffer_content = st.session_state.text_buffer or "Type your response..."
    st.markdown(f"<div class='buffer-box'>{buffer_content}</div>", unsafe_allow_html=True)

    # Core words or AI suggestions
    if not st.session_state.llm_mode:
        st.markdown("<div class='section-header'>CORE WORDS</div>", unsafe_allow_html=True)
        core_words = [
            ["aid", "any", "have", "of", "one", "make", "need", "say", "take", "the", "want"],
            ["all", "are", "he/her", "off", "or", "may", "no", "should", "tell", "then", "was"],
            ["also", "as", "help", "okay", "other", "maybe", "not", "some", "thank", "there", "when"],
            ["and", "at", "how", "on", "our", "might", "now", "stop", "that", "these", "where"],
        ]
        for row in core_words:
            cols = st.columns(len(row))
            for i, word in enumerate(row):
                with cols[i]:
                    if st.button(word, key=f"core_{word}", use_container_width=True):
                        add_word(word)
    else:
        st.markdown("<div class='section-header'>AI-GENERATED RESPONSES</div>", unsafe_allow_html=True)
        if st.session_state.llm_suggestions:
            num_suggestions = len(st.session_state.llm_suggestions)
            if num_suggestions <= 5:
                cols = st.columns(num_suggestions)
                for i, suggestion in enumerate(st.session_state.llm_suggestions):
                    with cols[i]:
                        if st.button(suggestion, key=f"llm_{i}", use_container_width=True):
                            st.session_state.text_buffer = suggestion
            else:
                for row_start in range(0, num_suggestions, 5):
                    row_end = min(row_start + 5, num_suggestions)
                    cols = st.columns(row_end - row_start)
                    for i, suggestion in enumerate(st.session_state.llm_suggestions[row_start:row_end]):
                        with cols[i]:
                            if st.button(suggestion, key=f"llm_{row_start + i}", use_container_width=True):
                                st.session_state.text_buffer = suggestion
        else:
            st.info("Click 'Generate Responses' in the sidebar to get AI suggestions")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Keyboard layout
    left_col, keyboard_col, right_col = st.columns([1, 6, 1])

    with left_col:
        nav_items = [("👥", "People"), ("📍", "Location"), ("📦", "Objects"),
                     ("📁", "Files"), ("🏠", "Home"), ("←", "Back")]
        for emoji, tooltip in nav_items:
            st.button(emoji, key=f"nav_{emoji}", help=tooltip, use_container_width=True)

    with keyboard_col:
        row1 = list("qwertyuiop")
        cols = st.columns(len(row1))
        for i, key in enumerate(row1):
            with cols[i]:
                if st.button(key.upper(), key=f"k1_{i}", use_container_width=True):
                    add_char(key)

        row2 = list("asdfghjkl")
        cols = st.columns([0.5] + [1]*9 + [0.5])
        for i, key in enumerate(row2):
            with cols[i+1]:
                if st.button(key.upper(), key=f"k2_{i}", use_container_width=True):
                    add_char(key)

        row3 = list("zxcvbnm")
        cols = st.columns([1.5] + [1]*7 + [1.5])
        for i, key in enumerate(row3):
            with cols[i+1]:
                if st.button(key.upper(), key=f"k3_{i}", use_container_width=True):
                    add_char(key)

        if st.button("SPACE", key="spacebar", use_container_width=True):
            add_char(" ")

    with right_col:
        st.button("❌", key="del", help="Delete word", use_container_width=True, on_click=del_word)
        st.button("✏️", key="edit", help="Edit", use_container_width=True)
        st.button("🗑️", key="clear", help="Clear all", use_container_width=True, on_click=clear_all)
        st.button("⚙️", key="settings", help="Settings", use_container_width=True)
        st.button("📤", key="share", help="Share", use_container_width=True)

        toggle_emoji = "🤖" if st.session_state.llm_mode else "💭"
        toggle_help = "Switch to Core Words" if st.session_state.llm_mode else "Switch to AI Responses"
        if st.button(toggle_emoji, key="llm_toggle", help=toggle_help, use_container_width=True):
            st.session_state.llm_mode = not st.session_state.llm_mode
            if st.session_state.llm_mode and st.session_state.incoming_question.strip():
                process_llm_generation()
            st.rerun()

if __name__ == "__main__":
    main()