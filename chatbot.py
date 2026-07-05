import json
import ssl
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

with open("faqs.json", "r") as file:
    faqs = json.load(file)

questions = []
answers = []

for faq in faqs:
    questions.append(faq["question"])
    answers.append(faq["answer"])

stop_words = set(stopwords.words("english"))

def preprocess(text):
    """Tokenize, lowercase, and remove stopwords."""
    text = text.lower()
    words = word_tokenize(text)
    filtered = [w for w in words if w.isalnum() and w not in stop_words]
    return " ".join(filtered)

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

SIMILARITY_THRESHOLD = 0.3

print("=" * 50)
print("   College FAQ Chatbot")
print("=" * 50)
print("Ask me anything about the college!")
print("Type 'exit' to quit.\n")

while True:
    user_question = input("You: ")

    if user_question.strip().lower() == "exit":
        print("Bot: Goodbye! Have a great day!")
        break

    if not user_question.strip():
        print("Bot: Please type a question.\n")
        continue


    processed_input = preprocess(user_question)


    if not processed_input.strip():
        print("Bot: Sorry, I didn't understand that. Could you rephrase?\n")
        continue

    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, question_vectors)

    best_score = similarity.max()
    best_match = similarity.argmax()

    if best_score < SIMILARITY_THRESHOLD:
        print("Bot: Sorry, I don't have an answer for that question.")
        print("     Try asking about admissions, fees, placements, hostel, etc.\n")
    else:
        print(f"Bot: {answers[best_match]}\n")

        