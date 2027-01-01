"""The paths that only a degraded input reaches.

Every test here was written by starting from an uncovered line and asking
the question first: *is this reachable at all?* Three answers came back, and
they are treated differently.

**Reachable and ordinary.** The legacy `dataset.csv` fallback is what a
checkout with no `data/` directory takes, and the missing-corpus error is
what one with neither takes. Both are real states of a real clone, and
neither had a test.

**Reachable only by a caller passing something broken.** The
`flagged.sum() == 0` guard in `choose_threshold` cannot fire for any cut
drawn from `np.unique(scores)` -- the largest cut always flags at least the
row it came from -- unless the scores contain NaN, because every comparison
against NaN is False. A model that emits NaN probabilities is broken, but
`choose_threshold` is exported and a caller can pass anything, so the guard
is what keeps it total rather than crashing on the way to a confusing
answer. Tested with the input that reaches it, and documented as the only
one that does.

**Not reachable, and therefore not tested.** Nothing here covers a process
entry point; `if __name__ == "__main__":` blocks are excluded in
`.coveragerc`, because a module that started a Flask server on import could
not be imported by a test at all. What those blocks *call* is covered
directly in `tests/test_cli_entry_points.py`.
"""
import contextlib
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import embeddings                          # noqa: E402
from pipeline import spamlib                             # noqa: E402

# Two words per message and none of them one character long: the default
# `token_pattern` wants at least two, so a fixture of ["a b", "c d"] gives
# TfidfVectorizer an empty vocabulary and a ValueError that has nothing to do
# with the test using it.
WORDS = ["free prize now", "see you at six"]


class StandInEncoder:
    """A fixed-width encoder that needs no torch.

    Named for what it is rather than what it holds -- an earlier version of
    this file called it `Fixed`, which says nothing about its job.
    """

    def __init__(self, width):
        self.width = width

    def get_sentence_embedding_dimension(self):
        return self.width

    def encode(self, texts, **_ignored):
        row = np.linspace(-1, 1, self.width)
        return np.tile(row, (len(texts), 1)).astype("float32")


@contextlib.contextmanager
def _fake_encoder(width):
    """Swap in the stand-in, and put the real loader back afterwards.

    A context manager rather than the same four lines of save-and-restore in
    every test: the cache has to be cleared on the way out as well, and an
    exception between the swap and the restore would otherwise leave every
    later test holding the stand-in.
    """
    original = embeddings.load_encoder
    embeddings.load_encoder = lambda model_dir=None: StandInEncoder(width)
    try:
        yield
    finally:
        embeddings.load_encoder = original
        embeddings.reset()


# ------------------------------------------------------- finding the corpus

def test_a_checkout_with_no_shard_directory_falls_back_to_dataset_csv(
        tmp_path, monkeypatch):
    """The original single-file corpus is still read when `data/` is absent,
    so an older checkout keeps training. That is the whole promise of
    keeping dataset.csv around, and nothing checked it."""
    legacy = tmp_path / "dataset.csv"
    legacy.write_text("label,text\nspam,win a free prize\nham,see you at six\n",
                      encoding="utf-8")
    monkeypatch.setattr(spamlib, "DATA_DIR", str(tmp_path / "no-shards-here"))
    monkeypatch.setattr(spamlib, "LEGACY_DATA_PATH", str(legacy))

    df = spamlib.load_data()
    assert len(df) == 2
    assert set(df["label"]) == {"spam", "ham"}
    assert "clean_text" in df.columns


def test_a_checkout_with_no_corpus_at_all_says_where_it_looked(tmp_path,
                                                               monkeypatch):
    """Both absent. The message names both places, because "no corpus" on
    its own does not tell anyone what to do about it."""
    monkeypatch.setattr(spamlib, "DATA_DIR", str(tmp_path / "nothing"))
    monkeypatch.setattr(spamlib, "LEGACY_DATA_PATH", str(tmp_path / "none.csv"))

    with pytest.raises(FileNotFoundError) as raised:
        spamlib.load_data()
    message = str(raised.value)
    assert "nothing" in message and "none.csv" in message


def test_the_real_dataset_csv_is_still_loadable():
    """The fallback is only a promise if the file it falls back to works.
    It is committed for exactly this reason -- CI has no .joblib artifacts,
    so the first test needing a model trains one."""
    df = spamlib.load_data(spamlib.LEGACY_DATA_PATH)
    assert len(df) > 0
    assert set(df["label"]) == {"spam", "ham"}


# ------------------------------------------------ the threshold, degenerate

def test_a_cut_that_flags_nothing_is_skipped_rather_than_scored():
    """The only input that reaches the `flagged.sum() == 0` guard.

    For finite scores it cannot fire: `np.unique(scores)` contains the
    maximum, and `scores >= max` is True for at least that row. NaN is the
    exception, because every comparison against it is False -- so a NaN in
    the score vector produces a candidate cut that flags nothing at all.

    Without the guard this still would not crash (`zero_division=0` handles
    the precision) but it would put a 0/0/0 row into the running best. The
    assertion is that a usable threshold comes back anyway.
    """
    scores = np.array([np.nan, 0.1, 0.4, 0.9, 0.95])
    y = np.array([1, 0, 0, 1, 1])

    cut, precision, recall, f1 = spamlib.choose_threshold(scores, y, floor=0.5)
    assert np.isfinite(cut), "a NaN cut was chosen"
    assert f1 > 0.0, "no threshold was usable"
    assert precision >= 0.5


def test_the_floor_falls_back_to_the_best_f1_when_it_cannot_be_reached():
    """A corpus that cannot be separated to the floor should return the best
    filter available, not one that flags nothing. `best or fallback` is the
    line, and a filter with no recall is the failure it avoids.

    The fixture has to be built rather than guessed at. The first attempt
    here was scores [0.4, 0.5, 0.6, 0.5, 0.4] against y [1, 0, 1, 0, 0],
    which looks unseparable and is not: the cut at 0.6 flags exactly one
    row, that row is spam, and precision is 1.0. The single highest-scoring
    message has to be *ham* for no cut to reach the floor.
    """
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([0, 1, 1, 1])

    cut, precision, recall, f1 = spamlib.choose_threshold(scores, y, floor=0.9)
    assert precision < 0.9, "this fixture was supposed to be unreachable"
    assert recall > 0.0, "it returned a filter that flags nothing"
    assert f1 > 0.0


def test_a_score_vector_with_no_usable_cut_returns_a_neutral_default():
    """The last resort, `(0.5, 0.0, 0.0, 0.0)`. Reached when the loop never
    finds a single candidate -- an empty score vector is the way in."""
    assert spamlib.choose_threshold(np.array([]), np.array([])) == (
        0.5, 0.0, 0.0, 0.0)


def test_the_trainer_says_so_when_the_floor_was_not_reached(capsys):
    """A precision figure below the floor is the one number in the report a
    reader must not skim past, so it gets a line of its own. Built from
    near-duplicate text with contradictory labels: nothing can separate it.
    """
    import pandas as pd

    rows = []
    for index in range(spamlib.CV_FOLDS * 2):
        rows.append({"label": "spam" if index % 2 else "ham",
                     "text": "hello there how are you today"})
    df = pd.DataFrame(rows)
    df["clean_text"] = df["text"].map(spamlib.clean_text)

    spamlib.train_and_evaluate(df, verbose=True)
    printed = capsys.readouterr().out
    assert "no threshold reached" in printed
    assert "%.2f" % spamlib.PRECISION_FLOOR in printed


# --------------------------------------------------------- small surfaces

def test_the_thresholded_model_says_what_it_is():
    """A repr is debugging equipment, and one that raises is worse than
    none. This one interpolates two attributes, either of which could go
    missing in a refactor of the wrapper."""
    from sklearn.naive_bayes import MultinomialNB

    wrapped = spamlib.Thresholded(MultinomialNB(), threshold=0.4559,
                                  name="Multinomial Naive Bayes")
    text = repr(wrapped)
    assert "Thresholded" in text
    assert "Multinomial Naive Bayes" in text
    assert "0.4559" in text


def test_the_features_are_sparse_whether_or_not_there_is_a_lexical_half():
    """One method, one return type.

    `_build` used to hand back the raw dense array when `lexical is None`
    and a CSR matrix otherwise, so callers lost the sparse interface
    depending on how the vectoriser had been constructed. `app.classify`
    asks the matrix for `.nnz`, which an ndarray does not have, so an
    embeddings-only vectoriser reached the web app as an AttributeError.
    Nothing wanted the dense form -- sklearn takes either -- it was just
    what `encode` happened to return.
    """
    from scipy import sparse

    with _fake_encoder(width=6):
        only = embeddings.SemanticFeatures(lexical=None).fit_transform(WORDS)
        both = embeddings.SemanticFeatures(
            lexical=spamlib.build_vectorizer(),
            cleaner=spamlib.clean_text).fit_transform(WORDS)

    assert sparse.issparse(only), "the embeddings-only matrix is not sparse"
    assert sparse.issparse(both)
    assert hasattr(only, "nnz") and hasattr(both, "nnz")


def test_an_embeddings_only_backend_has_nothing_to_explain():
    """The boundary, at its degenerate end.

    `explainable_width` tested `if width:`, and `lexical_width` is 0 when
    there is no lexical half -- so a zero was read as "plain vectoriser,
    explain every column" and the page would have listed all of the
    embedding dimensions as explainable words. The exact opposite of what
    the boundary exists for, from a falsy zero.
    """
    import app as web

    with _fake_encoder(width=6):
        features = embeddings.SemanticFeatures(lexical=None)
        matrix = features.fit_transform(WORDS)

    assert features.lexical_width == 0
    assert matrix.shape[1] == 6, "the fixture has only embedding columns"
    assert web.explainable_width(features) == 0, (
        "the embedding dimensions are being offered as explainable words")
    assert web.known_tokens(matrix[0], features) == 0, (
        "dense embedding columns are being counted as vocabulary hits")

    # And the ordinary case is unaffected: a plain tf-idf vectoriser has no
    # lexical_width attribute at all, and every column is a word.
    plain = spamlib.build_vectorizer()
    lexical = plain.fit_transform([spamlib.clean_text(w) for w in WORDS])
    assert web.explainable_width(plain) == lexical.shape[1]
    assert web.known_tokens(lexical[0], plain) == lexical[0].nnz


def test_the_embedding_features_can_skip_normalising_entirely():
    """`cleaner=None` means the lexical half gets the text as given.

    Not the configuration `spamlib.build_vectorizer` builds -- it always
    passes `clean_text` -- but the one a caller wants when the text is
    already normalised, and the branch is two lines from the one that is
    used constantly.
    """
    with _fake_encoder(width=4):
        features = embeddings.SemanticFeatures(
            lexical=spamlib.build_vectorizer(), cleaner=None)
        matrix = features.fit_transform(["text WIN to 80086",
                                         "see you at six"])

    assert matrix.shape[0] == 2

    # The shape tokens are the visible difference, and the only one worth
    # asserting: case folding is not evidence either way, because
    # TfidfVectorizer lowercases on its own whether clean_text ran or not.
    vocabulary = set(features.lexical.get_feature_names_out())
    assert "shortcodetoken" not in vocabulary, "the cleaner ran anyway"
    assert "80086" in vocabulary, "the literal short code should survive"


# --------------------------------------------------- a damaged artifact

@pytest.mark.parametrize("damage", [b"", b"not a pickle at all"],
                         ids=["truncated to nothing", "overwritten"])
def test_a_damaged_artifact_reads_as_missing_rather_than_raising(tmp_path,
                                                                 monkeypatch,
                                                                 damage):
    """Each loader promises (None, None) for a model it cannot use, and each
    caller relies on that to retrain or to say what to run. joblib reports
    an overwritten file as a KeyError, which spamlib's five-type list did
    not include, and cli/classify.py kept its own loader that caught
    FileNotFoundError only. So one interrupted save left the web app
    answering 500 on every request, and the CLI with a traceback."""
    from cli import classify as classify_cli

    broken = tmp_path / "model.joblib"
    broken.write_bytes(damage)
    assert spamlib.load_artifacts(str(broken), str(broken)) == (None, None)

    monkeypatch.setattr(classify_cli, "MODEL_PATH", str(broken))
    monkeypatch.setattr(classify_cli, "VECTORIZER_PATH", str(broken))
    assert classify_cli.load_artifacts() == (None, None)


# ----------------------------------------------------- leakage between folds

def test_a_word_only_the_scored_message_contains_cannot_move_its_score():
    """The out-of-fold scores were out of fold for the estimator and not for
    the features: the corpus was vectorised once, as a whole, and the matrix
    handed to cross-validation. So a word appearing in one message only
    still had a column, an idf weight, a fitted naive-Bayes log-probability
    and a share of that message's l2 norm -- all learned, in part, from the
    message being scored.

    If the extractor is fitted inside each fold, a word the training folds
    never saw is simply not in the vocabulary, and adding it to the scored
    message changes nothing about that message's score. Fold membership
    depends only on the labels and the seed, so it is the same row, in the
    same fold, both times.
    """
    from sklearn.naive_bayes import MultinomialNB

    corpus = spamlib.load_data()
    y = corpus["label"].map(spamlib.LABELS).to_numpy()
    before = spamlib._out_of_fold_scores(
        MultinomialNB(), spamlib.fold_features(spamlib.build_vectorizer(),
                                               corpus, y), y)

    marked = corpus.copy()
    row = 0
    marked.loc[row, "text"] = marked.loc[row, "text"] + " zqxvjk"
    marked.loc[row, "clean_text"] = spamlib.clean_text(marked.loc[row, "text"])
    after = spamlib._out_of_fold_scores(
        MultinomialNB(), spamlib.fold_features(spamlib.build_vectorizer(),
                                               marked, y), y)

    assert after[row] == before[row]


@pytest.mark.parametrize("entry_point", ["compare_models", "metrics"])
def test_neither_scorer_learns_features_from_the_message_it_scores(
        entry_point, monkeypatch):
    """The test above holds `fold_features` to the rule; this holds the two
    callers that publish a number to using it. Either could go back to
    vectorising the corpus once -- it is shorter, and it is what the code did
    until the second audit -- and every figure would still look plausible.

    Told apart without reconstructing the folds. A word only row 0 contains
    is added; with the extractor refitted per fold, the fold that scores row
    0 trains on exactly what it trained on before and cannot see the new
    word, so that fold's scores come back bit for bit the same. Fitted on
    the whole corpus, the vocabulary of every fold changes, and no fold's
    scores survive.
    """
    from sklearn.naive_bayes import MultinomialNB

    class Recording(MultinomialNB):
        """Keeps every fold's P(spam), in the order the folds are scored."""
        scored = []

        def predict_proba(self, X):
            probabilities = super().predict_proba(X)
            Recording.scored.append(probabilities[:, 1].tolist())
            return probabilities

    monkeypatch.setattr(spamlib, "candidate_models",
                        lambda embeddings=False: {"recording": Recording()})

    def scores(corpus):
        Recording.scored = []
        if entry_point == "compare_models":
            spamlib.compare_models(corpus, verbose=False)
        else:
            spamlib.metrics(corpus, spamlib.Thresholded(Recording()),
                            spamlib.build_vectorizer())
        return Recording.scored

    corpus = spamlib.load_data()
    marked = corpus.copy()
    marked.loc[0, "text"] = marked.loc[0, "text"] + " zqxvjk"
    marked.loc[0, "clean_text"] = spamlib.clean_text(marked.loc[0, "text"])

    before, after = scores(corpus), scores(marked)
    assert len(before) == len(after) == spamlib.CV_FOLDS, (
        "%s no longer scores one fold at a time" % entry_point)
    assert any(mine == yours for mine, yours in zip(before, after)), (
        "%s scored a message with features learned from it" % entry_point)


def test_messages_the_features_cannot_tell_apart_are_one_row(tmp_path):
    """The corpus was de-duplicated on the raw text, but tf-idf never sees
    the raw text: it sees clean_text, which strips punctuation and turns
    every short code, phone number and amount into a token for its kind. So
    "Text WIN to 80086" and "Text WIN to 80099!" stayed two rows with one
    feature vector between them, and with one in a training fold and the
    other in its test fold, a message was scored by a model that had been
    fitted on its exact features. The corpus has no such pair today; a
    template resent with a different number in each copy is how they
    arrive."""
    shard = tmp_path / "corpus.csv"
    shard.write_text("label,text\n"
                     "spam,Text WIN to 80086\n"
                     "spam,Text WIN to 80099!\n"
                     "ham,see you at six\n", encoding="utf-8")
    assert list(spamlib.load_data(str(shard))["text"]) == [
        "Text WIN to 80086", "see you at six"]


def _choose_threshold_by_sklearn(scores, y, floor):
    """The loop choose_threshold used to be: three sklearn metric calls per
    cut. Kept here as the reference the counted version must agree with."""
    from sklearn.metrics import f1_score, precision_score, recall_score
    best = fallback = None
    for cut in np.unique(scores):
        flagged = (scores >= cut).astype(int)
        if flagged.sum() == 0:
            continue
        row = (float(cut), precision_score(y, flagged, zero_division=0),
               recall_score(y, flagged, zero_division=0),
               f1_score(y, flagged, zero_division=0))
        if fallback is None or row[3] > fallback[3]:
            fallback = row
        if row[1] >= floor and (best is None or row[3] > best[3]):
            best = row
    return best or fallback or (0.5, 0.0, 0.0, 0.0)


def test_the_counted_threshold_search_agrees_with_sklearn():
    """choose_threshold counts true positives from sorted arrays instead of
    calling sklearn ~1,200 times a model, which took training from about 15
    seconds to under one (notes/CODE_AUDIT.md, 2026-10-05). Same answer on
    ties, NaN scores, a corpus with no spam and an unreachable floor."""
    rng = np.random.RandomState(1)
    for trial in range(23):
        n = rng.randint(0, 30)
        y = rng.randint(0, 2, n)
        scores = np.round(rng.rand(n), rng.randint(1, 4))      # plenty of ties
        if n and trial % 5 == 0:
            scores[rng.randint(n)] = np.nan
        if trial % 11 == 0:
            y[:] = 0
        for floor in (0.5, 0.9, 1.0):
            want = _choose_threshold_by_sklearn(scores, y, floor)
            got = spamlib.choose_threshold(scores, y, floor)
            assert tuple(map(float, got)) == tuple(map(float, want)), (trial, floor)
