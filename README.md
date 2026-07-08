# CodeAlpha_Project-Chatbot-for-FAQs
Chatbot for FAQs built using Python and NLP to answer frequently asked questions through a conversational interface. Features intent matching, automated responses, text preprocessing, and an easy-to-use interface. Developed as part of the CodeAlpha Internship to demonstrate chatbot and NLP fundamentals.

Author- Prem Somnath Sonawane

💬 CloudSync FAQ Chatbot (Python NLP Application)
This is a production-ready **FAQ Chatbot** web application written in Python. It uses natural language processing (NLP) to map user input questions to a pre-defined FAQ database of a fictional tech product "CloudSync".

🚀 Key Features
1. **FAQ Dataset**: A preloaded database of FAQs about CloudSync (including pricing, offline mode, encryption, sharing, etc.).

2. **Text Preprocessing**: Includes tokenization, lowercasing, punctuation removal, and stopwords filtering powered by **NLTK**.

3. **TF-IDF & Cosine Similarity**: Converts questions to vector representations using scikit-learn's `TfidfVectorizer` and calculates exact `cosine_similarity` to determine the closest match.

4. **Fallback Handling**: If similarity score falls below a customizable threshold (e.g. `0.3`), a polite fallback message is returned.

5. **Streamlit UI**: A gorgeous, interactive chat interface running in the browser.

---

🛠️ Local Installation & Run Instructions
To run this application on your local computer, follow these simple steps:

1. Prerequisites
Make sure you have **Python 3.9+** installed on your system. You can verify this by running:

```bash
python --version

```
2. Create a Virtual Environment (Recommended)
It is highly recommended to isolate your project dependencies using a virtual environment:

**On macOS/Linux:**

```bash
python -m venv venv

source venv/bin/activate

```
**On Windows:**

```bash
python -m venv venv

venv\Scripts\activate

```
3. Install Dependencies
Save the provided `requirements.txt` content into a file in your project folder, then run:

```bash
pip install -r requirements.txt

```
*Note: The NLTK stopwords and punkt tokenizers will download automatically on the first run inside the app.*

4. Save and Run the App
1. Save the generated Python code as **`app.py`**.

2. Run the Streamlit development server:

```bash
streamlit run app.py

```
5. Access the Web App
Open your browser and navigate to the address shown in the terminal (usually **`http://localhost:8501`**).

You can now type questions, adjust similarity thresholds, inspect raw text tokenization, and view the FAQ database!




CODE Execution:

import streamlit as st
import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. FAQ DATASET ---
# Fictional product FAQ data (dynamically populated from your Web Playground edits)
FAQ_DATASET = [
    {
        "question": "What is CloudSync and how does it work?",
        "answer": "CloudSync is a next-generation cloud storage and file synchronization service. It securely backs up your files in real-time across all your devices, including laptops, tablets, and smartphones, ensuring your data is always accessible."
    },
    {
        "question": "Is CloudSync free to use or does it have a pricing plan?",
        "answer": "We offer a Free Tier with up to 5GB of secure storage. For users needing more space, our Pro Plan starts at $4.99/month for 100GB, and our Business Plan is $14.99/user/month with unlimited storage and team collaboration tools."
    },
    {
        "question": "Does CloudSync support offline editing?",
        "answer": "Yes! You can view and edit your files offline. Any changes you make will be saved locally on your device and will automatically sync to the cloud as soon as your internet connection is restored."
    },
    {
        "question": "How secure is my data on CloudSync? Is there encryption?",
        "answer": "Your security is our top priority. CloudSync encrypts your files using AES-256 bit encryption both in transit (while being uploaded/downloaded) and at rest (while stored on our servers). We also support Two-Factor Authentication (2FA)."
    },
    {
        "question": "How many devices can I sync with a single account?",
        "answer": "The Free Tier supports syncing up to 3 devices simultaneously. Our Pro and Business plans offer unlimited device synchronization, allowing you to access your files on any number of laptops, tablets, and phones."
    },
    {
        "question": "How do I share files or folders with other users?",
        "answer": "Sharing is incredibly easy! Simply click on any file or folder in CloudSync, select \"Share\", and generate a secure link. You can set permissions (view-only or editor) and even protect your shared links with a password or expiration date."
    }
]

# --- 2. NLP PREPROCESSING SETUP ---
# NLTK-style Preprocessing Setup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Make sure standard NLTK resources are available
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
        nltk.download('stopwords')

download_nltk_data()
STOPWORDS = set(stopwords.words('english'))

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation using regex
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    clean_tokens = [tok for tok in tokens if tok not in STOPWORDS and tok.strip()]
    return ' '.join(clean_tokens)

# --- 3. TF-IDF VECTORIZATION & SIMILARITY MATCHING ---
# Preprocess the entire FAQ dataset questions
faq_questions = [faq['question'] for faq in FAQ_DATASET]
preprocessed_faqs = [preprocess_text(q) for q in faq_questions]

# Initialize and fit TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
# Fit on preprocessed FAQ questions to build vocabulary and TF-IDF matrix
faq_tfidf_matrix = vectorizer.fit_transform(preprocessed_faqs)

def get_chatbot_response(user_query, threshold=0.3):
    # Preprocess user query
    preprocessed_query = preprocess_text(user_query)
    
    # Check if preprocessed query has any tokens left
    if not preprocessed_query.strip():
        return "I'm sorry, I couldn't find an answer to that. Please try rephrasing with different keywords.", None, 0.0

    # Transform user query into the fitted TF-IDF space
    query_vector = vectorizer.transform([preprocessed_query])
    
    # Calculate Cosine Similarity between user query and all FAQs
    # shape: (1, num_faqs)
    similarities = cosine_similarity(query_vector, faq_tfidf_matrix)[0]
    
    # Find the index of the highest similarity score
    best_match_idx = np.argmax(similarities)
    highest_score = similarities[best_match_idx]
    
    # Fallback Mechanism: Threshold checking
    if highest_score < threshold:
        fallback_msg = "I'm sorry, I couldn't find a direct answer to that. Please try rephrasing your question or check our online manual!"
        return fallback_msg, None, highest_score
    else:
        matched_faq = FAQ_DATASET[best_match_idx]
        return matched_faq['answer'], matched_faq['question'], highest_score


# --- 4. STREAMLIT WEB INTERFACE ---
st.set_page_config(
    page_title="CloudSync FAQ Chatbot", 
    page_icon="💬", 
    layout="centered"
)

st.title("💬 CloudSync FAQ Chatbot")
st.markdown(
    "Ask me anything about CloudSync! This chatbot is powered by **Python**, "
    "**scikit-learn** (TF-IDF Vectorizer), and **NLTK** (NLP Preprocessing)."
)

# Custom threshold slider in sidebar
st.sidebar.header("Chatbot Settings")
sim_threshold = st.sidebar.slider(
    "Cosine Similarity Threshold", 
    min_value=0.1, 
    max_value=0.8, 
    value=0.3, 
    step=0.05,
    help="Fallback is triggered if highest similarity score falls below this value."
)

# Initialize chat history in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm your CloudSync support agent. Ask me about features, pricing, offline mode, sharing, or security!"}
    ]

# Display historical messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "meta" in msg:
            st.caption(msg["meta"])

# Handle new user input
if user_input := st.chat_input("Type your question here..."):
    # Display user's question
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)
        
    # Generate bot response
    with st.spinner("Analyzing similarity..."):
        response, matched_q, score = get_chatbot_response(user_input, sim_threshold)
        
    # Format metadata caption
    if matched_q:
        meta_info = f"Matched: \"{matched_q}\" (Score: {score:.3f})"
    else:
        meta_info = f"Fallback triggered (Highest similarity score: {score:.3f} < threshold: {sim_threshold})"
        
    # Display bot response
    st.session_state.messages.append({
        "role": "assistant", 
        "content": response,
        "meta": meta_info
    })
    
    with st.chat_message("assistant"):
        st.write(response)
        st.caption(meta_info)

# Expandable view of the current FAQ Dataset in Sidebar
with st.sidebar.expander("📚 View FAQ Knowledge Base"):
    for idx, faq in enumerate(FAQ_DATASET):
        st.markdown(f"**Q{idx+1}:** {faq['question']}")
        st.caption(f"**A:** {faq['answer']}")
        st.divider()
