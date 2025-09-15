# ============================================================
# LIBRARIES
# ============================================================
import streamlit as st
import pandas as pd
import json
from datetime import datetime


# ============================================================
# PAGE CONFIGURATION
# ============================================================
# Sets the app's title, icon, layout, and sidebar behaviour.
st.set_page_config(
    page_title="MND Device Onboarding",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS (ACCESSIBILITY & UI)
# ============================================================
# Styles the interface:
# - Card-like containers for each question
# - Comfortable text areas
# - Visible progress/headers
# - Friendly navigation affordances
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .question-container {
        background-color: #f8f9ff;
        padding: 25px;
        border-radius: 12px;
        border-left: 5px solid #4f8ef7;
        margin: 20px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .question-title {
        font-size: 18px;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 15px;
        line-height: 1.4;
    }
    .persona-selector {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
    }
    .stTextArea textarea {
        font-size: 16px !important;
        line-height: 1.5 !important;
        padding: 15px !important;
        border-radius: 8px !important;
        border: 2px solid #e0e0e0 !important;
        min-height: 80px !important;
    }
    .stTextArea textarea:focus {
        border-color: #4f8ef7 !important;
        box-shadow: 0 0 0 3px rgba(79, 142, 247, 0.1) !important;
    }
    .stSelectbox select {
        font-size: 16px !important;
        padding: 12px !important;
        border-radius: 8px !important;
    }
    .progress-indicator {
        background-color: #e9ecef;
        height: 8px;
        border-radius: 4px;
        margin: 20px 0;
        overflow: hidden;
    }
    .progress-bar {
        background-color: #4f8ef7;
        height: 100%;
        border-radius: 4px;
        transition: width 0.3s ease;
    }
    .save-button {
        background-color: #28a745;
        color: white;
        padding: 15px 30px;
        font-size: 18px;
        font-weight: bold;
        border-radius: 12px;
        border: none;
        cursor: pointer;
        width: 100%;
        margin: 20px 0;
    }
    .save-button:hover {
        background-color: #218838;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .section-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 12px;
        margin: 20px 0;
        text-align: center;
    }
    .navigation-buttons {
        display: flex;
        gap: 15px;
        margin: 20px 0;
    }
    .nav-button {
        flex: 1;
        padding: 12px 20px;
        font-size: 16px;
        border-radius: 8px;
        border: 2px solid #e0e0e0;
        background-color: #f8f9fa;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    .nav-button:hover {
        background-color: #e9ecef;
        border-color: #4f8ef7;
    }
    .nav-button.primary {
        background-color: #4f8ef7;
        color: white;
        border-color: #4f8ef7;
    }
    .nav-button.primary:hover {
        background-color: #3d7bd7;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# FRIENDLY QUESTION TEXT (ORDERED TO MATCH CSV FIELDS)
# ============================================================
# These 47 strings are the questions shown in the UI matching the data columns from output
QUESTION_TEXTS = [
    "What is your preferred name or nickname?",
    "What is your age?",
    "What languages do you speak?",
    "How would you describe your personality in 3–5 words?",
    "How do you prefer to communicate?",
    "What tones or styles should be avoided when talking to you?",
    "Do you prefer short or detailed responses?",
    "Should the assistant use emojis, exclamations, or expressive punctuation?",
    "Are there any words, expressions, or tones that frustrate or bother you?",
    "Do you want responses to be explained clearly or kept simple and brief?",
    "What is your relationship status?",
    "Do you have children?",
    "Do you have children (if yes, what are their gender)?",
    "Do you live alone or with someone?",
    "Who do you live with?",
    "How often do you attend events or social occasions per week?",
    "What kind of events do you usually attend?",
    "How many hospital or clinic visits do you have per month?",
    "Who do you frequently talk to?",
    "Where are you usually during conversations?",
    "What types of conversations do you often have?",
    "Are there any people you would like to communicate better with?",
    "Are there any situations where you would like to sound better in?",
    "Are there types of conversations that cause you stress or fatigue?",
    "Do people sometimes misunderstand your tone or intent?",
    "What are your hobbies and interests?",
    "What topics do you enjoy talking about most?",
    "What topics would you prefer to avoid?",
    "What moments or topics bring you joy or comfort?",
    "Are there stories, memories, or songs that you often return to?",
    "How do you usually express yourself when feeling low or frustrated?",
    "Is there anything you would like to say more often but find it hard to express?",
    "What traits or values matter most to you?",
    "Are there topics or types of jokes you find offensive or hurtful?",
    "What is your biggest source of emotional strength right now?",
    "Do you have favorite phrases or sayings you like to use?",
    "Would you like the assistant to reflect your religion, culture, or values in how it speaks?",
    "Should the assistant remember past conversations and bring them up again later?",
    "Do you want the responses to express certain tones by default?",
    "What kind of humor do you enjoy?",
    "How much effort does it take to select or type a response?",
    "Do you prefer the assistant to suggest replies or wait for you to write your own?",
    "Do you experience fatigue, attention limits, or effort challenges in prolonged conversations?",
    "How quickly do you want to “get to the point” in a conversation?",
    "Do you use any assistive communication tools/",
    "What type of devices are you most comfortable using?",
    "How long do you typically engage in a conversation before needing rest?",
]


# ============================================================
# DATA LOADING & PREPROCESSING
# ============================================================
@st.cache_data
# Load onboarding CSV. Expects ./data/Onboarding_QnA.csv
def load_onboarding_data():
    try:
        onboarding_df = pd.read_csv("data/Onboarding_QnA.csv")
        return onboarding_df
    except FileNotFoundError:
        st.error("Could not find Onboarding_QnA.csv file. Please ensure it's in the correct location.")
        return None

# Extract saved example persona responses from onboarding data
def get_persona_responses():
    df = load_onboarding_data()
    if df is None:
        return {}
    personas = {}
    for _, row in df.iterrows():
        persona_name = row.get('Persona', '')
        if pd.notna(persona_name) and str(persona_name).strip():
            personas[str(persona_name)] = dict(row)
    return personas

# Map CSV field keys (excluding 'Persona') to question texts
def get_field_question_pairs():
    df = load_onboarding_data()
    if df is None:
        return []
    field_names = [col for col in df.columns if col != 'Persona' and not df[col].isna().all()]
    if len(field_names) != len(QUESTION_TEXTS):
        st.error(f"Field count ({len(field_names)}) does not match question count ({len(QUESTION_TEXTS)}).")
        return []
    return list(zip(field_names, QUESTION_TEXTS))


# ============================================================
# SESSION STATE MANAGEMENT
# ============================================================
# Set initial UI state, current page, and placeholders
def initialize_session_state():
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 0
    if 'responses' not in st.session_state:
        st.session_state.responses = {}
    if 'persona_name' not in st.session_state:
        st.session_state.persona_name = ""
    if 'selected_example_persona' not in st.session_state:
        st.session_state.selected_example_persona = "Sarah Ahmed"


# ============================================================
# SAVE RESPONSES
# ============================================================
# Save the current persona and responses to onboarding_ui-test.csv (intended for testing)
def save_responses():
    if not st.session_state.persona_name.strip():
        st.error("Please enter a persona name before saving.")
        return False

    new_row = {"Persona": st.session_state.persona_name}
    new_row.update(st.session_state.responses)
    df = pd.DataFrame([new_row])

    df.to_csv("onboarding_ui-test.csv", index=False)
    st.success("Responses saved to onboarding_ui-test.csv.")
    return True


# ============================================================
# MAIN APP
# ============================================================
def main():
    # Title and subtitle
    st.title("📋 MND Device Onboarding")
    st.markdown("*Complete the setup questionnaire for your communication device*")
    
    # State + data
    initialize_session_state()
    personas = get_persona_responses()
    pairs = get_field_question_pairs()
    if not pairs:
        st.error("No questions found. Please check the onboarding data file and QUESTION_TEXTS.")
        return
    

    # --------------------------
    # Sidebar controls
    # --------------------------
    with st.sidebar:
        st.header("Configuration")
        
        # Persona name for this setup instance
        st.session_state.persona_name = st.text_input(
            "Patient/User Name:",
            value=st.session_state.persona_name,
            placeholder="Enter patient name",
            help="This will be the name for this configuration"
        )
        
        # Choose an example persona to prefill from
        if personas:
            st.session_state.selected_example_persona = st.selectbox(
                "Use responses from example persona:",
                options=list(personas.keys()),
                index=list(personas.keys()).index(st.session_state.selected_example_persona) 
                if st.session_state.selected_example_persona in personas else 0,
                help="Pre-fill answers with examples from existing personas"
            )
            
            # Load example responses into the current session
            if st.button("Load Example Responses"):
                selected_persona_data = personas[st.session_state.selected_example_persona]
                for field_key, _ in pairs:
                    if field_key in selected_persona_data:
                        st.session_state.responses[field_key] = str(selected_persona_data[field_key])
                st.success(f"Loaded responses from {st.session_state.selected_example_persona}")
                st.rerun()
        
        # Progress indicator
        st.markdown("### Progress")
        progress = len([fk for fk, _ in pairs if fk in st.session_state.responses and st.session_state.responses[fk].strip()]) / len(pairs)
        st.progress(progress)
        st.write(f"{int(progress * 100)}% Complete")
        
        # Navigation controls
        st.markdown("### Navigation")
        questions_per_page = 5
        total_pages = (len(pairs) + questions_per_page - 1) // questions_per_page
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Previous", disabled=st.session_state.current_page == 0):
                st.session_state.current_page = max(0, st.session_state.current_page - 1)
                st.rerun()
        with col2:
            if st.button("Next →", disabled=st.session_state.current_page >= total_pages - 1):
                st.session_state.current_page = min(total_pages - 1, st.session_state.current_page + 1)
                st.rerun()
        
        st.write(f"Page {st.session_state.current_page + 1} of {total_pages}")
        
        # Save button
        st.markdown("---")
        if st.button("💾 Save All Responses", type="primary"):
            save_responses()
    

    # --------------------------
    # Main content (current page)
    # --------------------------
    st.markdown(f"""
    <div class="section-header">
        <h2>Onboarding Questions - Page {st.session_state.current_page + 1}</h2>
        <p>Please answer the following questions to personalize your communication device</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get pairs for current page
    questions_per_page = 5
    start_idx = st.session_state.current_page * questions_per_page
    end_idx = min(start_idx + questions_per_page, len(pairs))
    current_pairs = pairs[start_idx:end_idx]
    
    # Loop through and render each (field_key, question_text)
    for i, (field_key, q_text) in enumerate(current_pairs):
        st.markdown(f"""
        <div class="question-container">
            <div class="question-title">
                {start_idx + i + 1}. {q_text}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Retrieve saved response or pre-fill from example persona
        current_value = st.session_state.responses.get(field_key, "")
        if not current_value and personas and st.session_state.selected_example_persona in personas:
            example_value = personas[st.session_state.selected_example_persona].get(field_key, "")
            if pd.notna(example_value):
                example_str = str(example_value).strip()
                if example_str and example_str.lower() != 'nan':
                    current_value = example_str
        
        # Input area for user's answer (saved under the CSV field key)
        response = st.text_area(
            f"Your response:",
            value=current_value,
            key=f"question_{field_key}",
            height=100,
            placeholder="Enter your response here...",
            help=f"Answer for: {q_text}"
        )
        st.session_state.responses[field_key] = response
        
        # Show example if it exists and differs from user response
        if (personas and st.session_state.selected_example_persona in personas and 
            field_key in personas[st.session_state.selected_example_persona]):
            example_response = personas[st.session_state.selected_example_persona][field_key]
            if pd.notna(example_response):
                example_str = str(example_response).strip()
                if (example_str and example_str.lower() != 'nan' and example_str != response):
                    with st.expander(f"💡 Example from {st.session_state.selected_example_persona}"):
                        st.write(f"*{example_str}*")
        
        st.markdown("---")
    

    # --------------------------
    # Bottom Navigation & Completion
    # --------------------------
    # We create a narrow center column so the two buttons sit next to each other
    left_pad, center_col, right_pad = st.columns([3, 2, 3])

    with center_col:
        prev_col, next_col = st.columns([1, 1], gap="small")

        with prev_col:
            st.button(
                "← Previous Page",
                key="nav_prev_bottom",
                use_container_width=True,
                disabled=(st.session_state.current_page == 0),
            )

        # Next or Complete (depending on last page)
        with next_col:
            if st.session_state.current_page < total_pages - 1:
                if st.button("Next Page →", key="nav_next_bottom", use_container_width=True):
                    st.session_state.current_page += 1
                    st.rerun()
            else:
                if st.button("🎉 Complete Setup", type="primary", key="complete_setup", use_container_width=True):
                    if save_responses():
                        st.balloons()
                        st.success("Onboarding completed successfully! Your device is now personalized.")
    
    
    # --------------------------
    # Footer
    # --------------------------
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 14px;">
        MND Device Onboarding System | All responses are saved locally and can be edited at any time
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()