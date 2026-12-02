from .tgenerator import create
from .ds_utils import save_dataset, load_dataset
from .tcollator import DataCollatorForTermExtraction

pos_to_ids = {"ADJ": 1, "ADP": 2, "ADV": 3, "AUX": 4, "CCONJ": 5,
       "DET": 6, "INTJ": 7, "NOUN": 8, "NUM": 9, "PART": 10,
       "PRON": 11, "PROPN": 12, "PUNCT": 13, "SCONJ": 14, "SYM": 15,
       "VERB": 16, "X": 17}

rel_to_ids = {"acl": 1, "advcl": 2, "advmod": 3, "amod": 4,
          "appos": 5, "aux": 6, "case": 7, "cc": 8, "ccomp": 9,
          "clf": 10, "compound": 11, "conj": 12, "cop": 13, "csubj": 14,
          "dep": 15, "det": 16, "discourse": 17, "dislocated": 18,
          "expl": 19, "fixed": 20, "flat": 21, "goeswith": 22, "iobj": 23,
          "list": 24, "mark": 25, "nmod": 26, "nsubj": 27, "nummod": 28,
          "obj": 29, "obl": 30, "orphan": 31, "parataxis": 32, "punct": 33,
          "reparandum": 34, "root": 35, "vocative": 36, "xcomp": 37}

num_of_pos_tags    = len(pos_to_ids) + 1
num_of_rel_tags    = len(rel_to_ids) + 1
num_of_npmi_tags   = 6
num_of_freq_tags   = 6
num_of_sim_tags    = 6
num_of_score_tags  = 6
num_of_st_imp_tags = 6
num_of_tr_imp_tags = 6
num_of_term_tags   = 2
num_of_head_tags   = 2
