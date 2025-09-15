<h1>Generative AI for Assistive Communication in Motor Neurone Disease (MND)</h1>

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

- <b>Python</b> (pandas, NumPy, requests, dotenv)  
- <b>Streamlit</b> (prototype UI and onboarding UI)  
- <b>Google Generative AI SDK</b> (Gemini API)  
- <b>DeepSeek API</b>  
- <b>Jupyter Notebooks</b> (evaluation pipelines)  
- <b>Excel</b> (survey data aggregation and analysis)  

---

<h2>Problem Statement</h2>
- <b>Goal:</b> Design and evaluate a prototype communication device that generates selectable response options for MND patients using LLMs.  
- <b>Users & stakeholders:</b> People with MND, AAC device manufacturers, healthcare providers, and AI-for-good organisations.  
- <b>Success criteria:</b> Responses must be generated quickly (<5 seconds), be easy to read, diverse, and aligned with persona style.  
- <b>Constraints:</b> Ethical AI use, safety (no sensitive data leakage), and accessibility (fatigue-aware).  

---

<h2>Data</h2>
- <b>Onboarding_QnA.csv</b> — 47-question onboarding survey per persona.  
- <b>Sarah_QnA.csv / Leo_QnA.csv / Urja_QnA.csv</b> — 90 manually authored Q&A examples per persona (30 per setting).  
- <b>Test_Qs.csv</b> — 30 unseen test questions (10 per setting) for evaluation.  
- <b>survey_results.xlsx</b> — scores from blind surveys comparing model outputs.  

All datasets are synthetic but modelled on realistic MND communication contexts.  

---

<h2>Methodology</h2>

1. <b>Data Generation</b>  
   - Created synthetic personas via onboarding surveys.  
   - Authored Q&A datasets for training (few-shot examples).  
   - Reserved test-set questions for unbiased evaluation.  

2. <b>Prototype Pipeline</b>  
   - Built two Jupyter notebooks:  
     - <code>singleQ_eval.ipynb</code> — execution time evaluation (single question).  
     - <code>testSetQ_eval.ipynb</code> — full evaluation across test-set.  
   - Iterated on prompt engineering: baseline, structured, strict, and Gemini-specific formats.  

3. <b>Evaluation</b>  
   - <b>Execution time:</b> average latency across models, prompts, and number of responses.  
   - <b>Readability:</b> Flesch Reading Ease (FRE).  
   - <b>Diversity:</b> cosine similarity between options (lower = more diverse).  
   - <b>Persona similarity:</b> cosine similarity to persona’s training answers.  
   - <b>Surveys:</b> blind user surveys comparing pairs of models.  

4. <b>Prototype User Interfaces</b>  
   - <b>onboarding_ui.py</b> — collects persona setup data.  
   - <b>prototype_ui.py</b> — main AAC interface with configurable persona, sentiment, model, and number of responses.  

---

<h2>Findings</h2>

- <b>Speed:</b> Gemini Flash-Lite was fastest (<1s for 1–5 responses). DeepSeek Reasoner was too slow for practical AAC (~20s per response set).  
- <b>Readability:</b> Gemini outputs were consistently higher FRE (plainer, easier to read). DeepSeek was heavier and harder to parse.  
- <b>Persona alignment:</b> DeepSeek outputs showed stronger persona-specific cues (religious expressions, sarcasm, family references). Gemini outputs were more general but reflected tone well.  
- <b>User surveys:</b> Participants strongly preferred Gemini Flash responses for their light, human-like quality.  
- <b>Best performing setups:</b>  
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
