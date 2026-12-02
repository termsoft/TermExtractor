from .term_extractor_extensions import TermExtractorConfig, TermExtractorEmbeddings, calc_logits, calc_loss
from .RobertaExtractor import RobertaExtractorConfig, RobertaExtractorEmbeddings, RobertaExtractor
from .XLMRobertaExtractor import XLMRobertaExtractorConfig, XLMRobertaExtractorEmbeddings, XLMRobertaExtractor

EXT_EMB = [
    "pos_embeddings", "rel_embeddings", "npmi_embeddings", "head_embeddings",
    "freq_embeddings", "sim_embeddings", "score_embeddings", "term_embeddings",
    "st_imp_embeddings", "tr_imp_embeddings"
]

pos_dim    = 16
rel_dim    = 16
npmi_dim   = 32
freq_dim   = 32
sim_dim    = 32
score_dim  = 32
term_dim   = 32
st_imp_dim = 32
tr_imp_dim = 32
head_dim   = 8
