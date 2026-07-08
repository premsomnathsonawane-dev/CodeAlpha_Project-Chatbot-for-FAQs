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
