import torch
import torch.nn as nn
import tdata
import tmodel


def calc_logits(sequence_output, num_of_classifier_heads, dropout, classifier):
    if num_of_classifier_heads == 1:
        sequence_output = dropout(sequence_output)
        logits = classifier(sequence_output)
    else:
        logits = []
        for i in range(num_of_classifier_heads):
            s = dropout[i](sequence_output)
            logits.append(classifier[i](s))
        logits = torch.stack(logits).mean(dim=0)
    return logits


def calc_loss(num_labels, labels, logits):
    loss = None
    if labels is not None:
        labels = labels.to(logits.device)
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, num_labels), labels.view(-1))
    return loss


class TermExtractorConfig():
    def __init__(self,
                 num_of_classifier_heads=1,
                 injection_point="B",
                 use_pos=False,
                 use_rel=False,
                 use_npmi=False,
                 use_head=False,
                 use_freq=False,
                 use_sim=False,
                 use_score=False,
                 use_term=False,
                 use_st_imp=False,
                 use_tr_imp=False,
                 **kwargs
    ):
        self.num_of_classifier_heads = num_of_classifier_heads
        self.injection_point = injection_point
        self.use_pos = use_pos
        self.use_rel = use_rel
        self.use_npmi = use_npmi
        self.use_head = use_head
        self.use_freq = use_freq
        self.use_sim = use_sim
        self.use_score = use_score
        self.use_term = use_term
        self.use_st_imp = use_st_imp
        self.use_tr_imp = use_tr_imp


class TermExtractorEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pos_embeddings = None
        self.rel_embeddings = None
        self.npmi_embeddings = None
        self.head_embeddings = None
        self.freq_embeddings = None
        self.sim_embeddings = None
        self.score_embeddings = None
        self.term_embeddings = None
        self.st_imp_embeddings = None
        self.tr_imp_embeddings = None
        self.combiner = None
        self.norm = None
        size = 0
        if config.use_pos:
            self.pos_embeddings = nn.Embedding(tdata.num_of_pos_tags, tmodel.pos_dim)
            size += tmodel.pos_dim
        if config.use_rel:
            self.rel_embeddings = nn.Embedding(tdata.num_of_rel_tags, tmodel.rel_dim)
            size += tmodel.rel_dim
        if config.use_npmi:
            self.npmi_embeddings = nn.Embedding(tdata.num_of_npmi_tags, tmodel.npmi_dim)
            size += tmodel.npmi_dim
        if config.use_head:
            self.head_embeddings = nn.Embedding(tdata.num_of_head_tags, tmodel.head_dim)
            size += tmodel.head_dim
        if config.use_freq:
            self.freq_embeddings = nn.Embedding(tdata.num_of_freq_tags, tmodel.freq_dim)
            size += tmodel.freq_dim
        if config.use_sim:
            self.sim_embeddings = nn.Embedding(tdata.num_of_sim_tags, tmodel.sim_dim)
            size += tmodel.sim_dim
        if config.use_score:
            self.score_embeddings = nn.Embedding(tdata.num_of_score_tags, tmodel.score_dim)
            size += tmodel.score_dim
        if config.use_term:
            self.term_embeddings = nn.Embedding(tdata.num_of_term_tags, tmodel.term_dim)
            size += tmodel.term_dim
        if config.use_st_imp:
            self.st_imp_embeddings = nn.Embedding(tdata.num_of_st_imp_tags, tmodel.st_imp_dim)
            size += tmodel.st_imp_dim
        if config.use_tr_imp:
            self.tr_imp_embeddings = nn.Embedding(tdata.num_of_tr_imp_tags, tmodel.tr_imp_dim)
            size += tmodel.tr_imp_dim
        if size > 0:
            hidden_size = config.hidden_size
            if config.model_type == "LSTM" and config.injection_point == "A":
                hidden_size *= 2
            self.combiner = nn.Linear(size, hidden_size)
            if config.injection_point == "A":
                self.norm = nn.LayerNorm(hidden_size)

    def restart(self):
        if self.pos_embeddings is not None:
            nn.init.normal_(self.pos_embeddings.weight, mean=0.0, std=0.02)
        if self.rel_embeddings is not None:
            nn.init.normal_(self.rel_embeddings.weight, mean=0.0, std=0.02)
        if self.npmi_embeddings is not None:
            nn.init.normal_(self.npmi_embeddings.weight, mean=0.0, std=0.02)
        if self.head_embeddings is not None:
            nn.init.normal_(self.head_embeddings.weight, mean=0.0, std=0.02)
        if self.freq_embeddings is not None:
            nn.init.normal_(self.freq_embeddings.weight, mean=0.0, std=0.02)
        if self.sim_embeddings is not None:
            nn.init.normal_(self.sim_embeddings.weight, mean=0.0, std=0.02)
        if self.score_embeddings is not None:
            nn.init.normal_(self.score_embeddings.weight, mean=0.0, std=0.02)
        if self.term_embeddings is not None:
            nn.init.normal_(self.term_embeddings.weight, mean=0.0, std=0.02)
        if self.st_imp_embeddings is not None:
            nn.init.normal_(self.st_imp_embeddings.weight, mean=0.0, std=0.02)
        if self.tr_imp_embeddings is not None:
            nn.init.normal_(self.tr_imp_embeddings.weight, mean=0.0, std=0.02)
        if self.combiner is not None:
            nn.init.normal_(self.combiner.weight, mean=0.0, std=0.02)
            if self.combiner.bias is not None:
                nn.init.zeros_(self.combiner.bias)
        if self.norm is not None:
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)

    def forward(self,
                pos_ids: torch.LongTensor | None = None,
                rel_ids: torch.LongTensor | None = None,
                npmi_ids: torch.LongTensor | None = None,
                head_ids: torch.LongTensor | None = None,
                freq_ids: torch.LongTensor | None = None,
                sim_ids: torch.LongTensor | None = None,
                score_ids: torch.LongTensor | None = None,
                term_ids: torch.LongTensor | None = None,
                st_imp_ids: torch.LongTensor | None = None,
                tr_imp_ids: torch.LongTensor | None = None,
                inputs_embeds: torch.FloatTensor | None = None
    ) -> torch.Tensor:

        embeddings = []
        if self.pos_embeddings is not None:
            embeddings.append(self.pos_embeddings(pos_ids))
        if self.rel_embeddings is not None:
            embeddings.append(self.rel_embeddings(rel_ids))
        if self.npmi_embeddings is not None:
            embeddings.append(self.npmi_embeddings(npmi_ids))
        if self.head_embeddings is not None:
            embeddings.append(self.head_embeddings(head_ids))
        if self.freq_embeddings is not None:
            embeddings.append(self.freq_embeddings(freq_ids))
        if self.sim_embeddings is not None:
            embeddings.append(self.sim_embeddings(sim_ids))
        if self.score_embeddings is not None:
            embeddings.append(self.score_embeddings(score_ids))
        if self.term_embeddings is not None:
            embeddings.append(self.term_embeddings(term_ids))
        if self.st_imp_embeddings is not None:
            embeddings.append(self.st_imp_embeddings(st_imp_ids))
        if self.tr_imp_embeddings is not None:
            embeddings.append(self.tr_imp_embeddings(tr_imp_ids))
        if embeddings:
            embeddings = self.combiner(torch.cat(embeddings, dim=-1))
            if inputs_embeds is not None:
                inputs_embeds += embeddings
            if self.norm is not None:
                inputs_embeds = self.norm(inputs_embeds)
        return inputs_embeds