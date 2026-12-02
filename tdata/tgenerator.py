import datasets


def create_features(noB=False):
    if noB:
        labels = ["O", "I"]
    else:
        labels = ["B", "I", "O"]
    features = {
        "tokens": datasets.Sequence(datasets.Value(dtype="string")),
        "labels": datasets.Sequence(
            datasets.features.ClassLabel(
                names=labels
            )
        ),
        "pos_ids":    datasets.Sequence(datasets.Value(dtype="int32")),
        "rel_ids":    datasets.Sequence(datasets.Value(dtype="int32")),
        "npmi_ids":   datasets.Sequence(datasets.Value(dtype="int32")),
        "head_ids":   datasets.Sequence(datasets.Value(dtype="int32")),
        "freq_ids":   datasets.Sequence(datasets.Value(dtype="int32")),
        "sim_ids":    datasets.Sequence(datasets.Value(dtype="int32")),
        "score_ids":  datasets.Sequence(datasets.Value(dtype="int32")),
        "term_ids":   datasets.Sequence(datasets.Value(dtype="int32")),
        "st_imp_ids": datasets.Sequence(datasets.Value(dtype="int32")),
        "tr_imp_ids": datasets.Sequence(datasets.Value(dtype="int32")),
    }
    return datasets.Features(features)


def create(data, uncased=False, noB=False):
    def generator():
        for d in data:
            pd = {}
            tokens = d["tokens"]
            if uncased:
                tokens = [tok.lower() for tok in tokens]
            pd["tokens"] = tokens
            pd["labels"] = d["labels"]
            pd["pos_ids"] = d["pos_ids"]
            pd["npmi_ids"] = d["npmi_ids"]
            pd["head_ids"] = d["head_ids"]
            pd["rel_ids"] = d["rel_ids"]
            pd["freq_ids"] = d["freq_ids"]
            pd["sim_ids"] = d["sim_ids"]
            pd["score_ids"] = d["score_ids"]
            pd["term_ids"] = d["term_ids"]
            pd["st_imp_ids"] = d["st_imp_ids"]
            pd["tr_imp_ids"] = d["tr_imp_ids"]
            yield pd

    return datasets.Dataset.from_generator(generator=generator, features=create_features(noB))
