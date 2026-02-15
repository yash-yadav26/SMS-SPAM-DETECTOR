import streamlit as st
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import pickle

# Page config
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

ps = PorterStemmer()
nltk.download('punkt')
nltk.download('stopwords')

# Load model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
mnb = pickle.load(open('model.pkl', 'rb'))

# Title
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>📩 SMS Spam Detector</h1>", unsafe_allow_html=True)
st.write("### Enter a message to check whether it is **Spam** or **Not Spam**")

# Text processing function
def text_transform(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return ' '.join(y)

# Input box
input_text = st.text_area("✉️ Enter your message here", height=120)

# Predict button
if st.button("🔍 Predict", use_container_width=True):

    if input_text.strip() == "":
        st.warning("Please enter a message first!")
    else:
        transformed_text = text_transform(input_text)
        vector_input = tfidf.transform([transformed_text])
        result = mnb.predict(vector_input)[0]

        st.markdown("---")

        if result == 1:
            st.error("🚨 This message is **SPAM**")
        else:
            st.success("✅ This message is **NOT SPAM**")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Python, NLTK, Scikit-learn & Streamlit")
