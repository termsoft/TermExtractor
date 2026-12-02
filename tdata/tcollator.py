import torch
from transformers import DataCollatorForTokenClassification

def pad(table, new_size, padding_side):
    if padding_side == "right":
        table = table + [0] * (new_size - len(table))
    else:
        table = [0] * (new_size - len(table)) + table
    return table


class DataCollatorForTermExtraction:
    def __init__(self,
                 tokenizer,
                 use_pos=False,
                 use_rel=False,
                 use_npmi=False,
                 use_head=False,
                 use_freq=False,
                 use_sim=False,
                 use_score=False,
                 use_term=False,
                 use_st_imp=False,
                 use_tr_imp=False):
        self.use_pos = use_pos
        self.use_rel = use_rel
        self.use_npmi=use_npmi
        self.use_head=use_head
        self.use_freq = use_freq
        self.use_sim = use_sim
        self.use_score=use_score
        self.use_term = use_term
        self.use_st_imp=use_st_imp
        self.use_tr_imp=use_tr_imp
        self.data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def __call__(self, features):
        pos = [f.pop("pos_ids") for f in features]
        rel = [f.pop("rel_ids") for f in features]
        npmi = [f.pop("npmi_ids") for f in features]
        heads = [f.pop("head_ids") for f in features]
        frq = [f.pop("freq_ids") for f in features]
        sim = [f.pop("sim_ids") for f in features]
        scores = [f.pop("score_ids") for f in features]
        terms = [f.pop("term_ids") for f in features]
        st_imp = [f.pop("st_imp_ids") for f in features]
        tr_imp = [f.pop("tr_imp_ids") for f in features]
        batch = self.data_collator(features)
        padding_side = self.data_collator.tokenizer.padding_side
        sequence_length = batch["input_ids"].shape[1]
        if self.use_pos:
            pos_vectors = []
            for p in pos:
                p = pad(p, sequence_length, padding_side)
                pos_vectors.append(torch.tensor(p))
            pos_vectors = torch.stack(pos_vectors)
            batch["pos_ids"] = pos_vectors
        if self.use_rel:
            rel_vectors = []
            for r in rel:
                r = pad(r, sequence_length, padding_side)
                rel_vectors.append(torch.tensor(r))
            rel_vectors = torch.stack(rel_vectors)
            batch["rel_ids"] = rel_vectors
        if self.use_npmi:
            npmi_vectors = []
            for n in npmi:
                n = pad(n, sequence_length, padding_side)
                npmi_vectors.append(torch.tensor(n))
            npmi_vectors = torch.stack(npmi_vectors)
            batch["npmi_ids"] = npmi_vectors
        if self.use_head:
            head_vectors = []
            for h in heads:
                h = pad(h, sequence_length, padding_side)
                head_vectors.append(torch.tensor(h))
            head_vectors = torch.stack(head_vectors)
            batch["head_ids"] = head_vectors
        if self.use_freq:
            frq_vectors = []
            for f in frq:
                f = pad(f, sequence_length, padding_side)
                frq_vectors.append(torch.tensor(f))
            frq_vectors = torch.stack(frq_vectors)
            batch["freq_ids"] = frq_vectors
        if self.use_sim:
            sim_vectors = []
            for s in sim:
                s = pad(s, sequence_length, padding_side)
                sim_vectors.append(torch.tensor(s))
            sim_vectors = torch.stack(sim_vectors)
            batch["sim_ids"] = sim_vectors
        if self.use_score:
            score_vectors = []
            for s in scores:
                s = pad(s, sequence_length, padding_side)
                score_vectors.append(torch.tensor(s))
            score_vectors = torch.stack(score_vectors)
            batch["score_ids"] = score_vectors
        if self.use_term:
            term_vectors = []
            for t in terms:
                t = pad(t, sequence_length, padding_side)
                term_vectors.append(torch.tensor(t))
            term_vectors = torch.stack(term_vectors)
            batch["term_ids"] = term_vectors
        if self.use_st_imp:
            st_imp_vectors = []
            for s in st_imp:
                s = pad(s, sequence_length, padding_side)
                st_imp_vectors.append(torch.tensor(s))
            st_imp_vectors = torch.stack(st_imp_vectors)
            batch["st_imp_ids"] = st_imp_vectors
        if self.use_tr_imp:
            tr_imp_vectors = []
            for t in tr_imp:
                t = pad(t, sequence_length, padding_side)
                tr_imp_vectors.append(torch.tensor(t))
            tr_imp_vectors = torch.stack(tr_imp_vectors)
            batch["tr_imp_ids"] = tr_imp_vectors
        return batch
