import getopt
import glob
import math
import os
import pickle
import regex
import stanza
import sys
import tdata
import torch
import numpy as np
import pandas as pd
import stopwordsiso as sw
from collections import Counter, defaultdict
from scipy.sparse import coo_matrix
from sentence_transformers import SentenceTransformer, util
from stop_words import safe_get_stop_words
from stopwords import safe_get_stopwords
import torch.nn.functional as F
import unicodedata
import nltk
from nltk.corpus import stopwords


def terminate(msg):
    print(msg)
    exit(1)


def is_number(s):
    return bool(regex.fullmatch(r'[\p{P}\d]+', s))


def is_punct(s):
    return bool(regex.fullmatch(r'[\p{P}]+$', s))


def is_valid_token(lemma):
    return not (lemma in stop_words or is_punct(lemma) or is_number(lemma))


def part_of_speech(word):
    x = word.upos
    if word.feats is not None:
        if x == "VERB" and "VerbForm=Ger" in word.feats:
            x = "VERB:GER"
    return x


def get_sentences_with_labels(input_files):
    sentences = []
    for file_path in input_files:
        with open(file_path, mode="r", encoding="utf-8") as f:
            tokens = []
            labels = []
            for row in f:
                row = row.strip()
                if row:
                    token, label = row.split("\t")
                    tokens.append(token)
                    labels.append(label)
                elif tokens:
                    sentences.append({"tokens": tokens, "labels": labels})
                    tokens = []
                    labels = []
            if tokens:
                sentences.append({"tokens": tokens, "labels": labels})
    return sentences


def tokenize_text(input_files, language):
    sentences = []
    stanza.download(language)
    nlp = stanza.Pipeline(lang=language, processors=["tokenize", "pos", "lemma", "depparse"],
                          tokenize_pretokenized=False)
    for file_path in input_files:
        with open(file_path, mode="r", encoding="utf-8") as f:
            text = f.read()
            doc = nlp(text)
            for s in doc.sentences:
                tokens = []
                pos = []
                rel = []
                lemmas = []
                for t in s.tokens:
                    words = t.words
                    if len(words) == 1:
                        word = words[0]
                    else:
                        word_ids = t.id
                        for w in words:
                            if w.head not in word_ids:
                                word = w
                                break
                    tokens.append(t.text)

                    pos.append(part_of_speech(word))
                    rel.append(word.deprel)
                    lemmas.append(word.lemma.lower())
                sentence = {"tokens": tokens, "pos": pos, "rel": rel, "lemmas": lemmas}
                sentence["pos_ids"] = [tdata.pos_to_ids.get(x, 0) for x in sentence["pos"]]
                sentence["rel_ids"] = [tdata.rel_to_ids.get(x, 0) for x in sentence["rel"]]
                sentence["head_ids"], sentence["head_dep"] = heads(s)
                sentences.append(sentence)
    return sentences


def analyze_sentences(sentences, language):
    stanza.download(language)
    nlp = stanza.Pipeline(lang=language, processors=["tokenize", "pos", "lemma", "depparse"],
                          tokenize_pretokenized=True)
    for sentence in sentences:
        s = " ".join(sentence["tokens"])
        s = nlp(s).sentences[0]
        tokens = s.tokens
        pos = []
        rel = []
        lemmas = []
        for t in tokens:
            for w in t.words:
                if w.head not in t.id:
                    pos.append(part_of_speech(w))
                    rel.append(w.deprel)
                    lemmas.append(w.lemma.lower())
                    break
        sentence["pos"] = pos
        sentence["rel"] = rel
        sentence["lemmas"] = lemmas
        sentence["pos_ids"] = [tdata.pos_to_ids.get(x, 0) for x in sentence["pos"]]
        sentence["rel_ids"] = [tdata.rel_to_ids.get(x, 0) for x in sentence["rel"]]
        sentence["head_ids"], sentence["head_dep"] = heads(s)


def heads(sentence):
    def token_index(word):
        for i, t in enumerate(tokens):
            for w in t.words:
                if id(w) == id(word):
                    return i
        return -1

    tokens = sentence.tokens
    words = sentence.words
    head_words = [w for w in words if part_of_speech(w) in head_pos]
    non_head_words = [w for w in words if part_of_speech(w) in non_head_pos]
    term_words = head_words + non_head_words
    head_ids = set()
    head_dep = {}
    for h in head_words:
        for w in term_words:
            if h.id == w.head:
                head_ids.add(id(h))
                hw = []
                for x in words:
                    if w.id == x.head:
                        if x.upos in det_adp:
                            hw.append(token_index(x))
                if hw:
                    head_index = token_index(h)
                    word_index = token_index(w)
                    if head_index + len(hw) + 1 == word_index:
                        head_dep[head_index] = (word_index, hw)
    heads = []
    for t in tokens:
        found = False
        for w in t.words:
            if id(w) in head_ids:
                heads.append(1)
                found = True
                break
        if not found:
            heads.append(0)
    return heads, head_dep


def calculate_frequencies_and_npmi(sentences):
    def calc_pmi(w1, w2):
        bigram = w1 + " " + w2
        p12 = bigram_frequencies[bigram] / nbg
        p1 = word_frequencies[w1] / ntok
        p2 = word_frequencies[w2] / ntok
        npmi = math.log2(p12 / (p1 * p2)) / (-math.log2(p12))
        if npmi < 0.2:
            npmic = 1
        elif npmi < 0.4:
            npmic = 2
        elif npmi < 0.6:
            npmic = 3
        elif npmi < 0.8:
            npmic = 4
        else:
            npmic = 5
        return npmi, npmic

    word_frequencies = {}
    bigram_frequencies = {}
    ntok = 0
    nbg = 0
    for sentence in sentences:
        lemmas = sentence["lemmas"]
        head_dep = sentence["head_dep"]
        previous_lemma = None
        for idx, lemma in enumerate(lemmas):
            ntok += 1
            word_frequencies[lemma] = word_frequencies[lemma] + 1 if lemma in word_frequencies else 1
            if previous_lemma is not None:
                bigram = previous_lemma + " " + lemma
                bigram_frequencies[bigram] = bigram_frequencies[bigram] + 1 if bigram in bigram_frequencies else 1
                nbg += 1
            if idx in head_dep:
                windex, _ = head_dep[idx]
                bigram = lemma + " " + lemmas[windex]
                bigram_frequencies[bigram] = bigram_frequencies[bigram] + 1 if bigram in bigram_frequencies else 1
                nbg += 1
            previous_lemma = lemma

    frq_max = 0
    for lemma in word_frequencies:
        if is_valid_token(lemma):
            frq = word_frequencies[lemma]
            if frq > frq_max:
                frq_max = frq
    log_base = math.pow(frq_max, 0.2)
    for sentence in sentences:
        sentence["freq"] = [word_frequencies[x] for x in sentence["lemmas"]]
        freq_ids = []
        for lemma, frq in zip(sentence["lemmas"], sentence["freq"]):
            if not is_valid_token(lemma):
                freq_ids.append(0)
            else:
                f = math.floor(math.log(frq, log_base))
                if f <= 0:
                    freq_ids.append(1)
                elif f >= 5:
                    freq_ids.append(5)
                else:
                    freq_ids.append(f + 1)
        sentence["freq_ids"] = freq_ids
    for sentence in sentences:
        lemmas = sentence["lemmas"]
        head_dep = sentence["head_dep"]
        previous_lemma = None
        previous_idx = -1
        npmis = []
        npmi_ids = []
        hw = []
        for idx, lemma in enumerate(lemmas):
            if previous_lemma is not None:
                if previous_idx in head_dep:
                    windex, hw = head_dep[previous_idx]
                    npmi, npmic = calc_pmi(previous_lemma, lemmas[windex])
                    npmis.append(npmi)
                    npmi_ids.append(npmic)
                elif previous_idx in hw:
                    npmis.append(npmi)
                    npmi_ids.append(npmic)
                    hw.remove(previous_idx)
                else:
                    npmi, npmic = calc_pmi(previous_lemma, lemma)
                    npmis.append(npmi)
                    npmi_ids.append(npmic)
            previous_lemma = lemma
            previous_idx = idx
        npmis.append(-1.0)
        npmi_ids.append(0)
        sentence["npmi"] = npmis
        sentence["npmi_ids"] = npmi_ids
        del sentence["head_dep"]


def calculate_cosine_distance(sentences):
    domain_vector = None
    for sentence in sentences:
        tokens = sentence["tokens"]
        sentence_emb = model.encode(" ".join(tokens), convert_to_tensor=True)
        if domain_vector is None:
            domain_vector = sentence_emb
        else:
            domain_vector = domain_vector + sentence_emb
    domain_vector /= len(sentences)
    word_embeddings = {}
    form_embeddings = {}
    for sentence in sentences:
        for word, lemma in zip(sentence["tokens"], sentence["lemmas"]):
            if is_valid_token(lemma):
                word_emb = form_embeddings.get(word, None)
                if word_emb is None:
                    word_emb = model.encode(word, convert_to_tensor=True)
                    form_embeddings[word] = word_emb
                item = word_embeddings.get(lemma, None)
                if item is None:
                    word_embeddings[lemma] = {"embedding": word_emb, "n": 1}
                else:
                    emb = item["embedding"]
                    n = item["n"]
                    word_embeddings[lemma] = {"embedding": emb + word_emb, "n": n + 1}
    distance = {}
    min_distance = 2.0
    max_distance = 0.0
    for lemma in word_embeddings:
        item = word_embeddings[lemma]
        word_emb = item["embedding"]
        n = item["n"]
        d = 1.0 - util.pytorch_cos_sim(word_emb / n, domain_vector)[0][0].item()
        distance[lemma] = d
        if d < min_distance:
            min_distance = d
        if d > max_distance:
            max_distance = d
    x = (max_distance - min_distance) / 5
    for sentence in sentences:
        sim = []
        sim_ids = []
        for lemma in sentence["lemmas"]:
            d = distance.get(lemma, None)
            if d is not None:
                sim.append(d)
                if d < min_distance + x:
                    sim_ids.append(5)
                elif d < min_distance + 2 * x:
                    sim_ids.append(4)
                elif d < min_distance + 3 * x:
                    sim_ids.append(3)
                elif d < min_distance + 4 * x:
                    sim_ids.append(2)
                else:
                    sim_ids.append(1)
            else:
                sim.append(2.0)
                sim_ids.append(0)
        sentence["sim"] = sim
        sentence["sim_ids"] = sim_ids


def calculate_word_importance(sentences):
    chunks, lemma_chunks = create_chunks(sentences)
    results = textrank_lemma_importance(
        chunks=chunks,
        lemmas=lemma_chunks,
        window_size=4,
        damping=0.85,
    )
    for sentence in sentences:
        tr_imp = []
        tr_imp_ids = []
        for lemma in sentence["lemmas"]:
            if lemma in results:
                x = results[lemma]
                tr_imp.append(float(x["importance"]))
                tr_imp_ids.append(int(x["importance_class"]))
            else:
                tr_imp.append(0.0)
                tr_imp_ids.append(0)
        sentence["tr_imp"] = tr_imp
        sentence["tr_imp_ids"] = tr_imp_ids

    results = word_importance(chunks, lemma_chunks)

    for sentence in sentences:
        st_imp = []
        st_imp_ids = []
        for lemma in sentence["lemmas"]:
            if lemma in results:
                x = results[lemma]
                st_imp.append(float(x["importance"]))
                st_imp_ids.append(int(x["importance_class"]))
            else:
                st_imp.append(0.0)
                st_imp_ids.append(0)
        sentence["st_imp"] = st_imp
        sentence["st_imp_ids"] = st_imp_ids


def textrank_lemma_importance(
    chunks,
    lemmas,
    window_size=4,
    damping=0.85,
    max_iter=200,
    tol=1e-10,
    num_classes=5,
    epsilon=1e-12,
):
    """
    Compute global lemma importance using weighted TextRank
    and classify scores using logarithmic intervals.

    Parameters
    ----------
    chunks : list[list[str]]
        Pretokenized document chunks.

    lemmas : list[list[str]]
        Lemmas aligned with chunks.

    language : str
        Language for NLTK stopwords.

    window_size : int
        Co-occurrence window size in original token positions.

    damping : float
        PageRank damping factor.

    max_iter : int
        Maximum number of PageRank iterations.

    tol : float
        L1 convergence tolerance.

    num_classes : int
        Number of importance classes (default: 5).

    epsilon : float
        Positive offset for logarithmic classification.

    Returns
    -------
    pandas.DataFrame
        Columns:
            lemma
            importance
            importance_class
    """

    columns = [
        "lemma",
        "importance",
        "importance_class",
    ]

    # --------------------------------------------------
    # 1. Validate arguments.
    # --------------------------------------------------

    if len(chunks) != len(lemmas):
        raise ValueError(
            "chunks and lemmas must have equal lengths."
        )

    if window_size < 2:
        raise ValueError("window_size must be >= 2.")

    if not 0 < damping < 1:
        raise ValueError(
            "damping must be between 0 and 1."
        )

    if max_iter < 1:
        raise ValueError("max_iter must be positive.")

    if tol <= 0:
        raise ValueError("tol must be positive.")

    if num_classes < 2:
        raise ValueError("num_classes must be >= 2.")

    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    for j, (words, chunk_lemmas) in enumerate(
        zip(chunks, lemmas)
    ):
        if len(words) != len(chunk_lemmas):
            raise ValueError(
                f"Chunk {j}: words and lemmas "
                "must have equal lengths."
            )

    # --------------------------------------------------
    # 2. Build vocabulary and weighted co-occurrence edges.
    # --------------------------------------------------

    lemma_to_id = {}
    id_to_lemma = []

    # (smaller_id, larger_id) -> co-occurrence count
    edge_weights = defaultdict(float)

    for words, chunk_lemmas in zip(chunks, lemmas):

        # Keep original positions so that stopword removal
        # does not artificially shorten token distances.
        tokens = []

        for pos, (word, lemma) in enumerate(
            zip(words, chunk_lemmas)
        ):
            if not is_valid_token(lemma):
                continue

            lemma = str(lemma).casefold()

            if lemma not in lemma_to_id:
                lemma_to_id[lemma] = len(id_to_lemma)
                id_to_lemma.append(lemma)

            tokens.append(
                (pos, lemma_to_id[lemma])
            )

        # Build co-occurrence edges within each chunk.
        # Never connect tokens across chunk boundaries.
        right = 0

        for left in range(len(tokens)):

            pos_i, id_i = tokens[left]

            if right < left + 1:
                right = left + 1

            while (
                right < len(tokens)
                and tokens[right][0] - pos_i < window_size
            ):
                right += 1

            for j in range(left + 1, right):

                _, id_j = tokens[j]

                # Ignore self-loops.
                if id_i == id_j:
                    continue

                a, b = sorted((id_i, id_j))

                # Increase edge weight for each co-occurrence.
                edge_weights[(a, b)] += 1.0

    n = len(id_to_lemma)

    if n == 0:
        return pd.DataFrame(columns=columns)

    # --------------------------------------------------
    # 3. Construct sparse adjacency matrix.
    # --------------------------------------------------

    rows = []
    cols = []
    data = []

    for (a, b), weight in edge_weights.items():

        # Undirected weighted graph.
        rows.extend([a, b])
        cols.extend([b, a])
        data.extend([weight, weight])

    adjacency = coo_matrix(
        (data, (rows, cols)),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()

    # --------------------------------------------------
    # 4. Compute weighted PageRank.
    # --------------------------------------------------

    degrees = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    nonzero = degrees > 0

    scores = np.full(
        n,
        1.0 / n,
        dtype=np.float64,
    )

    teleportation = (1.0 - damping) / n

    converged = False

    for _ in range(max_iter):

        contributions = np.zeros(
            n,
            dtype=np.float64,
        )

        contributions[nonzero] = (
            scores[nonzero] / degrees[nonzero]
        )

        # Redistribute PageRank mass from isolated nodes.
        dangling_mass = scores[~nonzero].sum()

        new_scores = (
            teleportation
            + damping * (
                adjacency.T @ contributions
                + dangling_mass / n
            )
        )

        difference = np.abs(
            new_scores - scores
        ).sum()

        scores = new_scores

        if difference < tol:
            converged = True
            break

    if not converged:
        print(
            "Warning: TextRank did not converge "
            f"within {max_iter} iterations."
        )

    # --------------------------------------------------
    # 5. Assign classes using logarithmic intervals.
    # --------------------------------------------------

    log_scores = np.log10(scores + epsilon)

    log_min = log_scores.min()
    log_max = log_scores.max()

    if np.isclose(log_min, log_max):
        classes = np.ones(n, dtype=int)

    else:
        normalized = (
            (log_scores - log_min)
            / (log_max - log_min)
        )

        classes = np.ceil(
            normalized * num_classes
        ).astype(int)

        classes = np.clip(
            classes,
            1,
            num_classes,
        )

    # --------------------------------------------------
    # 6. Return requested columns only.
    # --------------------------------------------------

    results = pd.DataFrame({
        "lemma": id_to_lemma,
        "importance": scores,
        "importance_class": classes,
    })

    lemma_dict = results.set_index("lemma")[["importance", "importance_class"]].to_dict("index")

    return lemma_dict


def word_importance(chunks,
                    lemmas,
                    batch_size=32,
                    weight_by_length=True,
                    num_classes=5,
                    epsilon=1e-12,
):
    tokenizer = model.tokenizer
    device = model.device
    if len(chunks) != len(lemmas):
        raise ValueError(
            "chunks and lemmas must have equal lengths."
        )

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if num_classes < 2:
        raise ValueError("num_classes must be >= 2.")

    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    for j, (words, chunk_lemmas) in enumerate(
        zip(chunks, lemmas)
    ):
        if len(words) != len(chunk_lemmas):
            raise ValueError(
                f"Chunk {j}: words and lemmas "
                "must have equal lengths."
            )

    columns = [
        "lemma",
        "importance",
        "importance_class",
    ]

    model.eval()

    if not tokenizer.is_fast:
        raise ValueError(
            "A fast tokenizer is required for word_ids()."
        )

    max_length = model.max_seq_length

    # --------------------------------------------------
    # 1. Tokenize chunks and map lemma occurrences.
    # --------------------------------------------------

    tokenized_chunks = []
    chunk_weights = []

    # lemma -> {chunk_idx: set(subword positions)}
    lemma_positions = defaultdict(
        lambda: defaultdict(set)
    )

    for words, chunk_lemmas in zip(chunks, lemmas):

        if not words:
            continue

        encoding = tokenizer(
            words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=True,
        )

        input_ids = encoding["input_ids"]
        word_ids = encoding.word_ids()

        chunk_idx = len(tokenized_chunks)
        tokenized_chunks.append(input_ids)

        chunk_weights.append(
            float(len(words)) if weight_by_length else 1.0
        )

        word_positions = defaultdict(list)

        for pos, word_idx in enumerate(word_ids):
            if word_idx is not None:
                word_positions[word_idx].append(pos)

        for word_idx, (word, lemma) in enumerate(
            zip(words, chunk_lemmas)
        ):
            if not is_valid_token(lemma):
                continue

            lemma = str(lemma).casefold()

            lemma_positions[lemma][chunk_idx].update(
                word_positions[word_idx]
            )

    if not tokenized_chunks or not lemma_positions:
        return pd.DataFrame(columns=columns)

    # --------------------------------------------------
    # 2. Batch embedding helper.
    # --------------------------------------------------

    def encode_sequences(sequences):
        embeddings_list = []

        for start in range(0, len(sequences), batch_size):

            batch = sequences[start:start + batch_size]

            padded = tokenizer.pad(
                {"input_ids": batch},
                padding=True,
                return_tensors="pt",
            )

            features = {
                key: value.to(device)
                for key, value in padded.items()
                if key in {
                    "input_ids",
                    "attention_mask",
                    "token_type_ids",
                }
            }

            with torch.inference_mode():
                embeddings = model(
                    features
                )["sentence_embedding"]

                embeddings = F.normalize(
                    embeddings,
                    p=2,
                    dim=1,
                )

            # Use float64 for accurate document aggregation.
            embeddings_list.append(
                embeddings.cpu().to(torch.float64)
            )

        return torch.cat(embeddings_list, dim=0)

    # --------------------------------------------------
    # 3. Original document representation.
    # --------------------------------------------------

    original_embeddings = encode_sequences(
        tokenized_chunks
    )

    weights = torch.tensor(
        chunk_weights,
        dtype=torch.float64,
    )

    document_sum = (
        original_embeddings * weights[:, None]
    ).sum(dim=0)

    document_norm = torch.linalg.vector_norm(
        document_sum
    )

    if document_norm.item() == 0:
        raise ValueError(
            "Original document embedding has zero norm."
        )

    # --------------------------------------------------
    # 4. Incremental global lemma deletion.
    # --------------------------------------------------

    lemma_deltas = {
        lemma: torch.zeros_like(document_sum)
        for lemma in lemma_positions
    }

    tasks = []

    for lemma, affected_chunks in lemma_positions.items():

        for chunk_idx, positions in affected_chunks.items():

            original_ids = tokenized_chunks[chunk_idx]

            modified_ids = [
                token_id
                for pos, token_id in enumerate(original_ids)
                if pos not in positions
            ]

            tasks.append(
                (lemma, chunk_idx, modified_ids)
            )

    for start in range(0, len(tasks), batch_size):

        batch_tasks = tasks[start:start + batch_size]

        modified_embeddings = encode_sequences(
            [task[2] for task in batch_tasks]
        )

        for i, (lemma, chunk_idx, _) in enumerate(
            batch_tasks
        ):

            delta = weights[chunk_idx] * (
                modified_embeddings[i]
                - original_embeddings[chunk_idx]
            )

            lemma_deltas[lemma] += delta

    # --------------------------------------------------
    # 5. Calculate global importance.
    # --------------------------------------------------

    lemma_names = []
    importance_scores = []

    for lemma, delta in lemma_deltas.items():

        modified_sum = document_sum + delta

        modified_norm = torch.linalg.vector_norm(
            modified_sum
        )

        if modified_norm.item() == 0:
            importance = np.nan
        else:
            similarity = (
                torch.dot(document_sum, modified_sum)
                / (document_norm * modified_norm)
            ).item()

            similarity = np.clip(
                similarity, -1.0, 1.0
            )

            importance = max(
                0.0,
                1.0 - similarity,
            )

        lemma_names.append(lemma)
        importance_scores.append(importance)

    results = pd.DataFrame({
        "lemma": lemma_names,
        "importance": importance_scores,
    })

    # --------------------------------------------------
    # 6. Logarithmic importance classes.
    # --------------------------------------------------

    scores = results["importance"].to_numpy(
        dtype=np.float64
    )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "Importance scores contain NaN or infinity."
        )

    log_scores = np.log10(scores + epsilon)

    log_min = log_scores.min()
    log_max = log_scores.max()

    if log_max == log_min:
        classes = np.ones(
            len(scores),
            dtype=int,
        )
    else:
        normalized = (
            (log_scores - log_min)
            / (log_max - log_min)
        )

        classes = np.ceil(
            normalized * num_classes
        ).astype(int)

        classes = np.clip(
            classes,
            1,
            num_classes,
        )

    results["importance_class"] = classes

    lemma_dict = results.set_index("lemma")[["importance", "importance_class"]].to_dict("index")

    return lemma_dict


def create_chunks(sentences):
    tokenizer = model.tokenizer
    max_len_single_sentence = tokenizer.max_len_single_sentence
    ntokens = 0
    chunks = []
    lemmatized_chunks = []
    chunk = []
    chunk_lemmas = []
    for sentence in sentences:
        tokens = sentence["tokens"]
        lemmas = sentence["lemmas"]
        encoding = tokenizer(tokens, is_split_into_words=True, truncation=True, return_tensors="pt")
        n = encoding.input_ids[0].shape[0]
        if ntokens + n < max_len_single_sentence:
            chunk += tokens
            chunk_lemmas += lemmas
            ntokens += n
        else:
            if ntokens == 0:
                chunks.append(tokens)
                lemmatized_chunks.append(lemmas)
            else:
                chunks.append(chunk)
                lemmatized_chunks.append(chunk_lemmas)
                chunk = []
                chunk_lemmas = []
                chunk += tokens
                chunk_lemmas += lemmas
                ntokens = n
    if chunk:
        chunks.append(chunk)
        lemmatized_chunks.append(chunk_lemmas)
    return chunks, lemmatized_chunks


def load_terms(path_to_terms):
    def add_term(term, terms, rank):
        head = term[0]
        tail = term[1:]
        if head in terms:
            dc = terms[head]
        else:
            dc = {}
            terms[head] = dc
        if tail:
            children = dc.get("children", None)
            if children is None:
                children = {}
                dc["children"] = children
            add_term(tail, children, rank)
        else:
            dc["score"] = rank

    def update_score(dc, x):
        score = dc.get("score", 0)
        if score > 0:
            if score <= x:
                score = 5
            elif score <= 2 * x:
                score = 4
            elif score <= 3 * x:
                score = 3
            elif score <= 4 * x:
                score = 2
            else:
                score = 1
            dc["score"] = score
        if "children" in dc:
            dc = dc["children"]
            for t in dc:
                update_score(dc[t], x)

    terms = {}
    max_rank = 0
    with open(path_to_terms, mode="r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cols = line.split("\t")
                rank = int(cols[1])
                term = cols[2].lower()
                cval = float(cols[4])
                if cval >= 1.0:
                    if rank > max_rank:
                        max_rank = rank
                    add_term(term.split(" "), terms, rank)
    x = math.floor(max_rank / 5)
    for t in terms:
        update_score(terms[t], x)
    return terms


def mark_terms(sentences, terms):
    for sentence in sentences:
        if terms is None:
            scores = [0] * len(sentence["lemmas"])
            bscores = [0] * len(sentence["lemmas"])
        else:
            scores = assign_scores(sentence["lemmas"], terms)
            bscores = [0 if s == 0 else 1 for s in scores]
        sentence["score_ids"] = scores
        sentence["term_ids"] = bscores


def assign_scores(tokens, terms):
    def accept(idx):
        t_start = -1
        t_len = 0
        t_score = 0
        dc = terms
        while idx < ntokens:
            t = tokens[idx]
            if t in dc:
                if t_start < 0:
                    t_start = idx
                dc = dc[t]
                s = dc.get("score", 0)
                if s > 0:
                    t_score = s
                    t_len = idx - t_start + 1
                dc = dc.get("children", None)
                if dc is None:
                    if t_len > 0:
                        return t_start, t_len, t_score
                    else:
                        dc = terms
                        t_start = -1
            else:
                if t_len > 0:
                    return t_start, t_len, t_score
                else:
                    dc = terms
                    t_start = -1
            idx += 1
        if t_len > 0:
            return t_start, t_len, t_score
        return None

    ntokens = len(tokens)
    scores = [0] * ntokens
    idx = 0
    acc = accept(idx)
    while acc is not None:
        t_start, t_len, t_score = acc
        for i in range(t_start, t_start + t_len):
            scores[i] = t_score
        idx = t_start + t_len
        acc = accept(idx)
    return scores


def assemble_data(input_files, language, path_to_terms, output_dest):
    if tokenize:
        sentences = tokenize_text(input_files, language)
    else:
        sentences = get_sentences_with_labels(input_files)
        analyze_sentences(sentences, language)
    calculate_frequencies_and_npmi(sentences)
    calculate_cosine_distance(sentences)
    calculate_word_importance(sentences)
    if path_to_terms:
        terms = load_terms(path_to_terms)
    else:
        terms = None
    mark_terms(sentences, terms)
    os.makedirs(os.path.dirname(output_dest), exist_ok=True)
    with open(output_dest, mode="wb") as f:
        pickle.dump((language, sentences), f)


head_pos = ["NOUN", "PROPN", "VERB:GER"]
non_head_pos = ["ADJ"]
det_adp = ["DET", "ADP"]
options = "Tl:m:t:o:"
long_options = ["tokenize", "language=", "model=", "terms=", "out="]
tokenize = False
language = "en"
model_path = None
path_to_terms = None
output_dest = None
args = None

try:
    opts, args = getopt.getopt(sys.argv[1:], options, long_options)
    for opt, arg in opts:
        if opt in ("-T", "--tokenize"):
            tokenize = True
        elif opt in ("-l", "--language"):
            language = arg
        elif opt in ("-m", "--model"):
            model_path = arg
        elif opt in ("-t", "--terms"):
            path_to_terms = arg
        elif opt in ("-o", "--out"):
            output_dest = arg
except getopt.error as err:
    terminate(f"Error: {str(err)}")

if model_path is None:
    if language == "en":
        model_path = "sentence-transformers/all-mpnet-base-v2"
    else:
        model_path = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_path)

input_files = []
if args:
    for arg in args:
        input_files.extend(glob.glob(arg))
input_files = sorted(input_files)
if input_files:
    if output_dest is not None:
        stop_words = safe_get_stop_words(language)
        if not stop_words:
            stop_words = safe_get_stopwords(language)
        if not stop_words:
            stop_words = sw.stopwords(language)
        assemble_data(input_files, language, path_to_terms, output_dest)
    else:
        terminate("Output must be specified.")
else:
    terminate("No data to process.")
