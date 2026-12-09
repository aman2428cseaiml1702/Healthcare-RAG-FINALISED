"""Unicode lexical retrieval over the same texts supplied to dense models."""

import unicodedata

import numpy as np
import regex
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN = regex.compile(r"[\p{L}\p{N}][\p{L}\p{M}\p{N}]*")


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


class Tfidf:
    def __init__(self, texts):
        self.word = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False,
                                    ngram_range=(1, 2), dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                    preprocessor=normalize_text, dtype=np.float32)
        self.word_index = self.word.fit_transform(texts)
        self.char_index = self.char.fit_transform(texts)

    def scores(self, claim):
        word = self.word_index @ self.word.transform([claim]).T
        char = self.char_index @ self.char.transform([claim]).T
        return ((word + char) * 0.5).toarray().ravel()


def normalize_text(text):
    return unicodedata.normalize("NFKC", text).casefold()


class Bm25:
    def __init__(self, texts, k1=1.5, b=0.75):
        documents = [tokens(text) for text in texts]
        self.index = BM25Okapi(documents, k1=k1, b=b)
        self.vocabulary_size = len(self.index.idf)

    def scores(self, claim):
        return self.index.get_scores(tokens(claim))

