<h1>Use of Generative AI for Assistive Communication in Motor Neuron Disease Patients</h1>

<h2>Description</h2>
This project was carried out in collaboration with <b>Rolls-Royce AI for Good</b> and co-supervised by Citibank as part of the MSc in Business Analytics Applied Research Project (City, University of London).  

The goal was to evaluate whether <b>large language models (LLMs)</b> can enhance <b>augmentative and alternative communication (AAC)</b> for people with Motor Neurone Disease (MND).  

MND often leads to loss of speech, and current AAC tools are slow and effort-intensive. Our prototype system uses LLMs to generate <b>personalised, selectable response options</b> that reflect a user’s personality, communication style, and preferences. This enables faster, more natural conversations compared to traditional typing.  

The project developed:
- Three synthetic personas (Sarah, Leonardo, Urja) with detailed onboarding questionnaires.  
- Q&A datasets across Medical, Work, and Family & Friends contexts.  
- Pipelines to generate, evaluate, and compare outputs from <b>DeepSeek</b> and <b>Gemini</b>.  
- A <b>Streamlit prototype UI</b> demonstrating real-time interaction.  
- A <b>comprehensive evaluation</b> using execution time, readability, diversity, persona similarity, and user surveys.  

---

<h2>Languages and Utilities Used</h2>

- **Python** (pandas, NumPy, requests, dotenv)  
- **Streamlit** (prototype UI and onboarding UI)  
- **Google Generative AI SDK** (Gemini API)  
- **DeepSeek API**  
- **Natural Language Processing (NLP)**  
- **Flesch Reading Ease**  
- **Cosine Similarity**  

---

<h2>Problem Statement</h2>

- **Goal:** Design and evaluate a prototype communication device that generates selectable response options for MND patients using LLMs.  
- **Users & stakeholders:** People with MND, AAC device manufacturers, healthcare providers, and AI-for-good organisations.  
- **Success criteria:** Responses must be generated quickly (<5 seconds), be easy to read, diverse, and aligned with persona style.  

---

<h2>Data</h2>

- **Onboarding_QnA.csv** — 47-question onboarding survey per persona.  
- **Sarah_QnA.csv / Leo_QnA.csv / Urja_QnA.csv** — 90 manually authored Q&A examples per persona (30 per setting).  
- **Test_Qs.csv** — 30 unseen test questions (10 per setting) for evaluation.  
- **survey_results.xlsx** — scores from blind surveys comparing model outputs.  

All datasets are synthetic but modelled on realistic MND communication contexts.  

---

<h2>Methodology</h2>

1. **Data Generation**  
   - Created synthetic personas via onboarding surveys.  
   - Authored Q&A datasets for training (few-shot examples).  
   - Reserved test-set questions for unbiased evaluation.  

2. **Prototype Pipeline**  
   - Built two Jupyter notebooks:  
     - `singleQ_eval.ipynb` — execution time evaluation (single question).  
     - `testSetQ_eval.ipynb` — full evaluation across test-set.  
   - Iterated on prompt engineering: baseline, structured, strict, and Gemini-specific formats.  

3. **Evaluation**  
   - **Execution time:** average latency across models, prompts, and number of responses.  
   - **Readability:** Flesch Reading Ease (FRE).  
   - **Diversity:** cosine similarity between options (lower = more diverse).  
   - **Persona similarity:** cosine similarity to persona’s training answers.  
   - **Surveys:** blind user surveys comparing pairs of models.  

4. **Prototype User Interfaces**  
   - **onboarding_ui.py** — collects persona setup data.  
   - **prototype_ui.py** — main AAC interface with configurable persona, sentiment, model, and number of responses.  

---

<h2>Findings</h2>

- **Speed:** Gemini Flash-Lite was fastest (<1s for 1–5 responses). DeepSeek Reasoner was too slow for practical AAC (~20s per response set).  
- **Readability:** Gemini outputs were consistently higher FRE (plainer, easier to read). DeepSeek was heavier and harder to parse.  
- **Persona alignment:** DeepSeek outputs showed stronger persona-specific cues (religious expressions, sarcasm, family references). Gemini outputs were more general but reflected tone well.  
- **User surveys:** Participants strongly preferred Gemini Flash responses for their light, human-like quality.  
- **Best performing setups:**  
  - Gemini Flash — Prompt 0, Temperature 1.5.  
  - DeepSeek Chat — Prompt 2, Temperature 1.5.  

---

<h2>Recommendations</h2>

- Gemini Flash should be the default model for production AAC prototypes due to speed and readability.  
- DeepSeek Chat is useful where stronger persona embedding is required, but latency remains a barrier.  
- Future iterations should integrate with existing AAC devices (eye-tracking tablets, VOCA systems).  
- Expand evaluation to real MND patients and larger user surveys.  

---

<h2>Limitations</h2>

- Synthetic personas and small focus group limit generalisability.  
- Only Gemini 2.5 and DeepSeek Chat/Reasoner were tested due to API restrictions.  
- Evaluation metrics do not fully capture emotional appropriateness or fatigue reduction.  

---

<h2>Future Work</h2>

- Collect real MND patient data for training and evaluation.  
- Include additional models (ChatGPT, Claude, Llama).  
- Add advanced metrics (keystroke saving ratio, task success rate).  
- Explore automatic input parsing (multi-question/context understanding).  
- Ensure strong ethics, safety, and privacy protections for personalisation.  

---
