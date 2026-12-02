import torch
import torch.nn as nn
import transformers.models.xlm_roberta.modeling_xlm_roberta as xlm_roberta_model
from transformers import XLMRobertaConfig, XLMRobertaForTokenClassification
from transformers.modeling_outputs import TokenClassifierOutput
from transformers.utils import TransformersKwargs
from tmodel import TermExtractorConfig, TermExtractorEmbeddings, calc_logits, calc_loss
from typing import Unpack


class XLMRobertaExtractorConfig(XLMRobertaConfig, TermExtractorConfig):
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
        XLMRobertaConfig.__init__(self, **kwargs)
        TermExtractorConfig.__init__(self,
            num_of_classifier_heads=num_of_classifier_heads,
            injection_point=injection_point,
            use_pos=use_pos,
            use_rel=use_rel,
            use_npmi=use_npmi,
            use_head=use_head,
            use_freq=use_freq,
            use_sim=use_sim,
            use_score=use_score,
            use_term=use_term,
            use_st_imp=use_st_imp,
            use_tr_imp=use_tr_imp)


class XLMRobertaExtractorEmbeddings(xlm_roberta_model.XLMRobertaEmbeddings):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        token_type_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values_length: int = 0,
        norm_and_drop: bool = True
    ) -> torch.Tensor:

        if position_ids is None:
            if input_ids is not None:
                position_ids = self.create_position_ids_from_input_ids(
                    input_ids, self.padding_idx, past_key_values_length
                )
            else:
                position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds, self.padding_idx)

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        batch_size, seq_length = input_shape

        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids.expand(position_ids.shape[0], -1)
                buffered_token_type_ids = torch.gather(buffered_token_type_ids, dim=1, index=position_ids)
                token_type_ids = buffered_token_type_ids.expand(batch_size, seq_length)
            else:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = embeddings + position_embeddings
        if norm_and_drop:
            embeddings = self.LayerNorm(embeddings)
            embeddings = self.dropout(embeddings)
        return embeddings


class XLMRobertaExtractor(XLMRobertaForTokenClassification):
    config_class = XLMRobertaExtractorConfig

    def __init__(self, config):
        super().__init__(config)
        self.extractor_embeddings = None
        if any([config.use_pos, config.use_rel, config.use_npmi, config.use_head,
               config.use_freq, config.use_sim, config.use_score, config.use_term,
               config.use_st_imp, config.use_tr_imp]):
            self.extractor_embeddings = TermExtractorEmbeddings(config)
            if config.injection_point == "B":
                self.roberta.embeddings = XLMRobertaExtractorEmbeddings(config)
        if config.num_of_classifier_heads > 1:
            classifier_dropout = (
                config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
            )
            self.dropout = torch.nn.ModuleList([nn.Dropout(classifier_dropout)
                                                for _ in range(config.num_of_classifier_heads)])
            self.classifier = torch.nn.ModuleList([nn.Linear(config.hidden_size, self.config.num_labels)
                                                   for _ in range(config.num_of_classifier_heads)])

    def restart(self):
        if self.extractor_embeddings is not None:
            self.extractor_embeddings.restart()
        if self.config.num_of_classifier_heads > 1:
            for c in self.classifier:
                nn.init.normal_(c.weight, mean=0.0, std=0.02)
                if c.bias is not None:
                    nn.init.zeros_(c.bias)

    def forward(self,
        input_ids= None,
        attention_mask= None,
        token_type_ids= None,
        position_ids= None,
        inputs_embeds= None,
        labels= None,
        pos_ids = None,
        rel_ids = None,
        npmi_ids = None,
        head_ids = None,
        freq_ids = None,
        sim_ids = None,
        score_ids = None,
        term_ids = None,
        st_imp_ids = None,
        tr_imp_ids = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor] | TokenClassifierOutput:
        if self.extractor_embeddings is not None:
            if self.config.injection_point == "A":
                outputs = self.roberta(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    return_dict=True,
                    **kwargs)
                sequence_output = outputs[0]
                sequence_output = self.extractor_embeddings(
                    pos_ids=pos_ids,
                    rel_ids=rel_ids,
                    npmi_ids=npmi_ids,
                    head_ids=head_ids,
                    freq_ids=freq_ids,
                    sim_ids=sim_ids,
                    score_ids=score_ids,
                    term_ids=term_ids,
                    st_imp_ids=st_imp_ids,
                    tr_imp_ids=tr_imp_ids,
                    inputs_embeds=sequence_output)
            else:
                inputs_embeds = self.roberta.embeddings(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    norm_and_drop=False)
                inputs_embeds = self.extractor_embeddings(
                    pos_ids=pos_ids,
                    rel_ids=rel_ids,
                    npmi_ids=npmi_ids,
                    head_ids=head_ids,
                    freq_ids=freq_ids,
                    sim_ids=sim_ids,
                    score_ids=score_ids,
                    term_ids=term_ids,
                    st_imp_ids=st_imp_ids,
                    tr_imp_ids=tr_imp_ids,
                    inputs_embeds=inputs_embeds)
                outputs = self.roberta(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True,
                    **kwargs)
                sequence_output = outputs[0]
        else:
            outputs = self.roberta(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                return_dict=True,
                **kwargs)
            sequence_output = outputs[0]

        logits = calc_logits(sequence_output, self.config.num_of_classifier_heads, self.dropout, self.classifier)
        loss = calc_loss(self.num_labels, labels, logits)

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
