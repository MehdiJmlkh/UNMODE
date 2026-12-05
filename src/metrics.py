import numpy as np
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from collections import Counter
from itertools import combinations



def self_bleu(generations, ngram=4):
    """
    Compute Self-BLEU.

    Args:
        generations (list[str]): Generated responses.
        ngram (int): BLEU order (1-4).

    Returns:
        float: Mean Self-BLEU score.
    """
    if len(generations) < 2:
        return 0.0

    tokenized = [
        word_tokenize(text.lower())
        for text in generations
    ]

    weights = {
        1: (1.0, 0.0, 0.0, 0.0),
        2: (0.5, 0.5, 0.0, 0.0),
        3: (1/3, 1/3, 1/3, 0.0),
        4: (0.25, 0.25, 0.25, 0.25),
    }

    smoothing = SmoothingFunction().method1

    scores = []

    for i, candidate in enumerate(tokenized):
        references = [
            ref
            for j, ref in enumerate(tokenized)
            if j != i
        ]

        score = sentence_bleu(
            references,
            candidate,
            weights=weights[ngram],
            smoothing_function=smoothing,
        )

        scores.append(score)

    return float(np.mean(scores))


def cross_bleu(generations_a, generations_b, ngram=4):
    """
    Compute BLEU similarity between two sets of generations.

    Args:
        generations_a (list[str]): Candidate generations.
        generations_b (list[str]): Reference generations.
        ngram (int): BLEU order (1-4).

    Returns:
        float: Mean cross-BLEU score.
    """
    if len(generations_a) == 0 or len(generations_b) == 0:
        return 0.0

    tokenized_a = [
        word_tokenize(text.lower())
        for text in generations_a
    ]

    tokenized_b = [
        word_tokenize(text.lower())
        for text in generations_b
    ]

    weights = {
        1: (1.0, 0.0, 0.0, 0.0),
        2: (0.5, 0.5, 0.0, 0.0),
        3: (1/3, 1/3, 1/3, 0.0),
        4: (0.25, 0.25, 0.25, 0.25),
    }

    smoothing = SmoothingFunction().method1

    scores = []

    for candidate in tokenized_a:
        score = sentence_bleu(
            tokenized_b,          # references from the other set
            candidate,
            weights=weights[ngram],
            smoothing_function=smoothing,
        )

        scores.append(score)

    return float(np.mean(scores))


def distinct_n(texts, n=2):
    """
    Compute Distinct-n over a list of texts.

    Args:
        texts (list[str]): Generated responses.
        n (int): n-gram size.

    Returns:
        float: Distinct-n score.
    """
    total_ngrams = 0
    unique_ngrams = set()

    for text in texts:
        tokens = text.split()

        if len(tokens) < n:
            continue

        ngrams = zip(*(tokens[i:] for i in range(n)))

        for ng in ngrams:
            unique_ngrams.add(ng)
            total_ngrams += 1

    if total_ngrams == 0:
        return 0.0

    return len(unique_ngrams) / total_ngrams


def average_num_words(responses):
    """
    Compute the average number of words in a list of responses.

    Args:
        responses (list[str])

    Returns:
        float
    """
    if not responses:
        return 0.0

    return sum(len(word_tokenize(response)) for response in responses) / len(responses)


def cosine_similarity(a, b):
    if a == None or b == None:
        return 0.0
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

def average_pairwise_similarity(embeddings):
    """
    Compute the average cosine similarity over all unique pairs.

    Parameters
    ----------
    embeddings : list of vectors

    Returns
    -------
    float
        Average pairwise cosine similarity.
    """
    n = len(embeddings)

    if n < 2:
        return 1.0

    similarities = [
        cosine_similarity(embeddings[i], embeddings[j])
        for i, j in combinations(range(n), 2)
    ]

    return np.mean(similarities)


def average_cross_similarity(embeddings_a, embeddings_b):
    """
    Compute the average cosine similarity between two sets of embeddings.

    Parameters
    ----------
    embeddings_a : list of vectors
        First set of embeddings.

    embeddings_b : list of vectors
        Second set of embeddings.

    Returns
    -------
    float
        Average cosine similarity between all cross pairs.
    """
    if isinstance(embeddings_a, float) or isinstance(embeddings_b, float):
        return None
    
    similarities = [
        cosine_similarity(a, b)
        for a in embeddings_a
        for b in embeddings_b
    ]
    
    return np.mean(similarities)



def find_mode_response(embeddings):
    n = len(embeddings)

    avg_sims = []

    for i in range(n):
        sim = np.mean([
            cosine_similarity(embeddings[i], embeddings[j])
            for j in range(n) if j != i
        ])
        avg_sims.append(sim)

    mode_idx = np.argmax(avg_sims)

    return mode_idx