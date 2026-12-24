import json
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)


class FAQChatbot:

    def __init__(self):

        # Initialize Porter Stemmer
        self.stemmer = PorterStemmer()

        # Load FAQ questions and answers
        with open("faqs.json", "r", encoding="utf-8") as file:
            self.faqs = json.load(file)

        # Extract questions
        self.questions = [
            faq["question"] for faq in self.faqs
        ]

        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.preprocess,
            token_pattern=None
        )

        # Convert FAQ questions into vectors
        self.question_vectors = self.vectorizer.fit_transform(
            self.questions
        )

    # Text preprocessing
    def preprocess(self, text):

        # Convert text into lowercase
        text = text.lower()

        # Remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Tokenization
        tokens = word_tokenize(text)

        # Stopword removal
        stop_words = [
            "is", "the", "a", "an", "of", "in",
            "to", "for", "and", "are", "how",
            "what", "where", "can", "i", "my"
        ]

        cleaned_words = []

        for word in tokens:

            if word not in stop_words:

                # Apply stemming
                stemmed_word = self.stemmer.stem(word)

                cleaned_words.append(stemmed_word)

        return cleaned_words

    # Find the best matching FAQ
    def get_answer(self, user_question):

        # Convert user question into vector
        user_vector = self.vectorizer.transform(
            [user_question]
        )

        # Calculate cosine similarity
        similarity_scores = cosine_similarity(
            user_vector,
            self.question_vectors
        )

        # Find highest similarity score
        best_match_index = similarity_scores.argmax()

        best_score = similarity_scores[0][best_match_index]

        # Check similarity threshold
        if best_score < 0.15:

            return (
                "Sorry, I couldn't understand your question. "
                "Please try asking another question."
            )

        # Return matching answer
        return self.faqs[best_match_index]["answer"]