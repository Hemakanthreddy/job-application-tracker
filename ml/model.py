"""Email status model: loading and prediction without scikit-learn.

The trained model is stored as plain JSON (vocabulary, IDF weights and the
linear classifier's weights), not as a pickle file. That means:

* the app can use the model without installing scikit-learn or numpy;
* loading it can never run code from the file (unlike pickle);
* the model file is small and readable in a git diff.

The maths below reproduces scikit-learn's TfidfVectorizer (unigrams and
bigrams, sublinear tf, L2 normalisation) followed by multinomial logistic
regression. tests/test_ml.py checks that both give the same probabilities.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

# Same pattern as scikit-learn's default: words of two or more characters.
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")

FORMAT_VERSION = 1


def tokenize(text: str) -> list[str]:
    """Lower-case words plus every pair of neighbouring words."""
    words = TOKEN_PATTERN.findall(text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    known_terms: int  # how many words or pairs of the email the model knows


class EmailStatusModel:
    def __init__(
        self,
        labels: list[str],
        terms: list[str],
        idf: list[float],
        weights: list[list[float]],
        intercept: list[float],
        fallback_label: str = "Other",
    ):
        if not (len(terms) == len(idf) == len(weights)):
            raise ValueError("terms, idf and weights must have the same length")
        if any(len(row) != len(labels) for row in weights):
            raise ValueError("every weight row needs one value per label")
        if len(intercept) != len(labels):
            raise ValueError("intercept needs one value per label")
        if fallback_label not in labels:
            raise ValueError("fallback label must be one of the labels")

        self.labels = labels
        self.fallback_label = fallback_label
        self._index = {term: number for number, term in enumerate(terms)}
        self._idf = idf
        self._weights = weights
        self._intercept = intercept

    @classmethod
    def from_dict(cls, data: dict) -> "EmailStatusModel":
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"unsupported model format {data.get('format')!r} "
                f"(expected {FORMAT_VERSION})"
            )
        return cls(
            labels=data["labels"],
            terms=data["terms"],
            idf=data["idf"],
            weights=data["weights"],
            intercept=data["intercept"],
            fallback_label=data.get("fallback_label", "Other"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EmailStatusModel":
        return cls.from_dict(json.loads(Path(path).read_text("utf-8")))

    def predict_proba(self, text: str) -> tuple[dict[str, float], int]:
        counts: dict[int, int] = {}
        for term in tokenize(text):
            number = self._index.get(term)
            if number is not None:
                counts[number] = counts.get(number, 0) + 1

        if not counts:
            uniform = 1 / len(self.labels)
            return {label: uniform for label in self.labels}, 0

        values = {
            number: (1 + math.log(count)) * self._idf[number]
            for number, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in values.values()))

        scores = list(self._intercept)
        for number, value in values.items():
            scaled = value / norm
            row = self._weights[number]
            for column in range(len(scores)):
                scores[column] += scaled * row[column]

        top = max(scores)
        exps = [math.exp(score - top) for score in scores]
        total = sum(exps)

        return (
            {label: e / total for label, e in zip(self.labels, exps, strict=True)},
            sum(counts.values()),
        )

    def predict(self, text: str) -> Prediction:
        probabilities, known = self.predict_proba(text)

        if known == 0:
            # Nothing in the email is known to the model: do not guess.
            return Prediction(self.fallback_label, 0.0, probabilities, 0)

        label = max(probabilities, key=probabilities.get)
        return Prediction(label, probabilities[label], probabilities, known)
