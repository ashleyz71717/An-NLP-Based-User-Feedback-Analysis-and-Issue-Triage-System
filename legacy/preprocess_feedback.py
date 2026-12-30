import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

def preprocess_review(text):
    sentence_tokens = []
    text = text.replace("’", "'")

    for sentence in sent_tokenize(text):
        words = word_tokenize(sentence, preserve_line=True)
        cleaned_words = []

        for word in words:
            word = word.lower()
            if word.isalpha() or word == "n't":
                cleaned_words.append(word)

        sentence_tokens.append(cleaned_words)

    return sentence_tokens


if __name__ == "__main__":
    example = "The app is not working. I can't upload a file."
    print(preprocess_review(example))