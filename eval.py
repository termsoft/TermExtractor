import getopt
import json
import os
import pickle
import sys
import torch
import datasets
from sklearn import metrics
from tdata import load_dataset
from transformers import AutoConfig, AutoTokenizer, AutoModelForTokenClassification
from tmodel import (RobertaExtractor, XLMRobertaExtractor, ModernBertExtractor,
                    LSTMExtractor, HybridExtractor, HybridExtractorConfig)

def eval_dataset(dataset):
    named_entities = set()
    for entry in dataset:
        if translate_labels:
            labels = [model.config.id2label[i] for i in entry["labels"]]
        else:
            labels = entry["labels"]
        true_labels.extend(labels)
        key = "lemmas" if use_lemmas else "tokens"
        update(true_terms, extract_terms(entry[key], labels))
        predicted = predict(entry)
        update(predicted_terms, predicted)
        if include_ne or exclude_ne:
            predicted = predict_ne(entry)
            named_entities.update(predicted)
    if include_ne:
        update(predicted_terms, named_entities)
    elif exclude_ne:
        remove(predicted_terms, named_entities)


def predict(entry):
    predicted_terms = []
    for tokenizer, model in zip(tokenizers, models):
        predicted = predict_terms(entry, tokenizer, model)
        extend(predicted_terms, predicted)
    return predicted_terms


def predict_terms(entry, tokenizer, model):
    sentence = entry["tokens"]
    inputs = tokenizer(sentence, is_split_into_words=True, truncation=True, return_tensors="pt")
    word_ids = inputs.word_ids()
    if model.config.use_pos:
        pos_ids = align(entry["pos_ids"], word_ids)
        inputs["pos_ids"] = pos_ids
    if model.config.use_rel:
        rel_ids = align(entry["rel_ids"], word_ids)
        inputs["rel_ids"] = rel_ids
    if model.config.use_npmi:
        npmi_ids = align(entry["npmi_ids"], word_ids)
        inputs["npmi_ids"] = npmi_ids
    if model.config.use_head:
        head_ids = align(entry["head_ids"], word_ids)
        inputs["head_ids"] = head_ids
    if model.config.use_freq:
        freq_ids = align(entry["freq_ids"], word_ids)
        inputs["freq_ids"] = freq_ids
    if model.config.use_sim:
        sim_ids = align(entry["sim_ids"], word_ids)
        inputs["sim_ids"] = sim_ids
    if model.config.use_score:
        score_ids = align(entry["score_ids"], word_ids)
        inputs["score_ids"] = score_ids
    if model.config.use_term:
        term_ids = align(entry["term_ids"], word_ids)
        inputs["term_ids"] = term_ids
    if model.config.use_st_imp:
        st_imp_ids = align(entry["st_imp_ids"], word_ids)
        inputs["st_imp_ids"] = st_imp_ids
    if model.config.use_tr_imp:
        tr_imp_ids = align(entry["tr_imp_ids"], word_ids)
        inputs["tr_imp_ids"] = tr_imp_ids
    inputs = inputs.to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    predictions = torch.argmax(logits, dim=2)
    predictions = [p.item() for p in predictions[0]]
    predictions = assign_labels(predictions, word_ids)
    predictions = [model.config.id2label[i] for i in predictions]
    if len(sentence) > len(predictions):
        predictions.extend(["O"] * (len(sentence) - len(predictions)))
    predicted_labels.extend(predictions)
    if labeled_text_path:
        labeled_text.append((sentence, predictions))
    words = entry["lemmas"] if use_lemmas else sentence
    return extract_terms(words, predictions)


def predict_ne(entry):
    sentence = entry["tokens"]
    inputs = ner_tokenizer(sentence, is_split_into_words=True, truncation=True, return_tensors="pt")
    word_ids = inputs.word_ids()
    inputs = inputs.to(device)
    with torch.no_grad():
        logits = ner_model(**inputs).logits
    predictions = torch.argmax(logits, dim=2)
    predictions = [p.item() for p in predictions[0]]
    predictions = assign_labels(predictions, word_ids)
    predictions = [ner_model.config.id2label[i].split("-")[0] for i in predictions]
    if len(sentence) > len(predicted_terms):
        predictions.extend(["O"] * (len(sentence) - len(predictions)))
    words = entry["lemmas"] if use_lemmas else sentence
    return extract_terms(words, predictions)


def update(terms, new_terms):
    for t in new_terms:
        if t in terms:
            terms[t] += 1
        else:
            terms[t] = 1


def extend(terms, new_terms):
    for t in terms:
        if t in new_terms:
            new_terms.remove(t)
    terms.extend(new_terms)


def remove(terms, out_terms):
    for t in out_terms:
        if t in terms:
            del terms[t]


def align(values, word_ids):
    aligned = []
    for word_idx in word_ids:
        if word_idx is None:
            aligned.append(0)
        else:
            aligned.append(values[word_idx])
    return torch.tensor([aligned])


def assign_labels(predictions, word_ids):
    assigned = []
    previous = None
    for p, w in zip(predictions, word_ids):
        if w is not None:
            if w == previous:
                x = assigned[-1]
                if p < x:
                    assigned[-1] = p
            else:
                assigned.append(p)
            previous = w
    return assigned


def extract_terms(sentence, labels):
    terms = []
    t = ""
    for w, label in zip(sentence, labels):
        w = w.lower()
        match label:
            case "B":
                if t:
                    terms.append(t)
                t = w
            case "I":
                if t:
                    t += " " + w
                elif i_o:
                    t = w
            case "O":
                if t:
                    terms.append(t)
                t = ""
    if t:
        terms.append(t)
    return terms


def terminate(msg):
    print(msg)
    exit(1)


options = "vBNnLm:d:l:t:x:y:z:"
long_options = ["verbose", "noB", "include_ne", "exclude_ne", "lemmas", "model=", "dataset=", "labels=",  "terms=", "x=", "y=", "z="]
model_path = None
dataset_path = None
results_path = None
labeled_text_path = None
out_dir = None
include_ne = False
exclude_ne = False
use_lemmas = False
translate_labels = True
i_o = False
verbose = False
x = None
y = None
z = None

try:
    opts, args = getopt.getopt(sys.argv[1:], options, long_options)
    for opt, arg in opts:
        if opt in ("-l", "--labels"):
            labeled_text_path = arg
        elif opt in ("-L", "--lemmas"):
            use_lemmas = True
        elif opt in ("-B", "--noB"):
            i_o = True
        elif opt in ("-N", "--include_ne"):
            include_ne = True
        elif opt in ("-n", "--exclude_ne"):
            exclude_ne = True
        elif opt in ("-m", "--model"):
            if model_path is None:
                model_path = []
            model_path.append(arg)
        elif opt in ("-d", "--dataset"):
            dataset_path = arg
        elif opt in ("-t", "--terms"):
            out_dir = arg
        elif opt in ("-v", "--verbose"):
            verbose = True
        elif opt in ("-x", "--x"):
            x = arg
        elif opt in ("-y", "--y"):
            y = arg
        elif opt in ("-z", "--z"):
            z = arg
except getopt.error as err:
    terminate(f"Error: {str(err)}")

if model_path is None:
    terminate("Model must be specified.")
if dataset_path is None:
    terminate("No data to evaluate.")
if include_ne and exclude_ne:
    terminate("Cannot include and exclude named entities at the same time.")
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
try:
    data = load_dataset(dataset_path)
    data = data["test"]
except:
    try:
        data = datasets.load_from_disk(dataset_path)
    except:
        try:
            with open(dataset_path, mode="rb") as f:
                language, data = pickle.load(f)
            translate_labels = False
        except:
            terminate("Unknown dataset format.")
if include_ne or exclude_ne:
    ner_tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
    ner_model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
    ner_model = ner_model.to(device)
tokenizers = []
models = []
for path in model_path:
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
        model_type = config["model_type"]
    if model_type == "LSTM":
        add_prefix_space = True
        model = LSTMExtractor.from_pretrained(path)
        model.config.id2label = {int(k): v for k, v in model.config.id2label.items()}
    elif model_type == "Hybrid":
        model = HybridExtractor.from_pretrained(path)
        add_prefix_space = "roberta" in model.config.encoder_name
        model.config.id2label = {int(k): v for k, v in model.config.id2label.items()}
    elif model_type == "roberta":
        model = RobertaExtractor.from_pretrained(path)
        add_prefix_space = True
    elif model_type == "xlm-roberta":
        model = XLMRobertaExtractor.from_pretrained(path)
        add_prefix_space = True
    elif model_type == "modernbert":
        model = ModernBertExtractor.from_pretrained(path)
        add_prefix_space = False
    else:
        terminate(f"{path} has unsupported model type: {model_type}.")
    tokenizer = AutoTokenizer.from_pretrained(path, add_prefix_space=add_prefix_space)
    model = model.to(device)
    model.eval()
    tokenizers.append(tokenizer)
    models.append(model)
true_labels = []
predicted_labels = []
labeled_text = []
true_terms = {}
predicted_terms = {}
eval_dataset(data)
true_predicted_terms = {k:v for k,v in predicted_terms.items() if k in true_terms}
ntt = len(true_terms)
npt = len(predicted_terms)
nptt = len(true_predicted_terms)
precision = nptt / npt if npt > 0 else 0.0
recall = nptt / ntt if ntt > 0 else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0
result_bio = metrics.precision_recall_fscore_support(true_labels, predicted_labels, average='macro',
                                                     labels=['B', 'I', 'O'], zero_division=0.0)
result_bi = metrics.precision_recall_fscore_support(true_labels, predicted_labels, average='macro',
                                                    labels=['B', 'I'], zero_division=0.0)
if verbose:
    header = f"Dataset: {os.path.join(os.path.split(os.path.split(dataset_path)[0])[1], os.path.split(dataset_path)[1])}; "
    for path in model_path:
        header += f"Model: {os.path.join(os.path.split(os.path.split(path)[0])[1], os.path.split(path)[1])}; "
    if include_ne:
        header += "(add named entities)"
    elif exclude_ne:
        header += "(remove named entities)"
    print(header)
    print(f"Labels: B, I, O                  Labels: B, I                     Terms: T = {ntt}; P = {npt}, TP = {nptt}")
    print(f"P = {result_bio[0]:.2f}; R = {result_bio[1]:.2f}; F1 = {result_bio[2]:.2f}    "
          f"P = {result_bi[0]:.2f}; R = {result_bi[1]:.2f}; F1 = {result_bi[2]:.2f}    "
          f"P = {precision:.2f}; R = {recall:.2f}; F1 = {f1:.2f}\n")
else:
    rec = f""
    if x is not None:
        rec += f"{x}\t"
    if y is not None:
        rec += f"{y}\t"
    if z is not None:
        rec += f"{z}\t"
    rec += f"{result_bio[0]:.2f}\t{result_bio[1]:.2f}\t{result_bio[2]:.2f}\t" + \
           f"{result_bi[0]:.2f}\t{result_bi[1]:.2f}\t{result_bi[2]:.2f}\t" + \
           f"{ntt}\t{npt}\t{nptt}\t{precision:.2f}\t{recall:.2f}\t{f1:.2f}"
    print(rec)

if labeled_text:
    os.makedirs(os.path.dirname(labeled_text_path), exist_ok=True)
    with open(labeled_text_path, mode="w", encoding="utf-8") as f:
        for e in labeled_text:
            sentence, labels = e
            for w, l in zip(sentence, labels):
                f.write(f"{w}\t{l}\n")
            f.write("\n")
if out_dir is not None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "true.txt"), mode="w") as f:
        for t in sorted(true_terms, key=lambda s: s.lower()):
            f.write(f"{t}\t{true_terms[t]}\n")

    with open(os.path.join(out_dir, "predicted.txt"), mode="w") as f:
        for t in sorted(predicted_terms, key=lambda s: s.lower()):
            f.write(f"{t}\t{predicted_terms[t]}\n")

    with open(os.path.join(out_dir, "true_predicted.txt"), mode="w") as f:
        for t in sorted(true_predicted_terms, key=lambda s: s.lower()):
            f.write(f"{t}\t{true_predicted_terms[t]}\n")
