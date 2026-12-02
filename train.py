import evaluate
import getopt
import math
import numpy as np
import os
import sys
import tmodel
import torch
from transformers import AutoTokenizer, AutoConfig, Trainer, TrainingArguments, TrainerCallback, EarlyStoppingCallback
from tdata import DataCollatorForTermExtraction, load_dataset
from tmodel import RobertaExtractor, XLMRobertaExtractor

NUM_OF_EPOCHS = 20
BATCH_SIZE = 32
WARMUP_RATIO = 0.1


class FreezeAwareTrainer(Trainer):
    def __init__(self, speed=1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unfreeze_speed = speed
        self.unfreezedLayers = 0

    def unfreeze(self):
        if self.unfreezedLayers == 0:
            freeze_encoder(self.model)
        elif self.unfreezedLayers < len(self.model.get_encoder().layer):
            unfreeze_last_k_layers(self.model, self.unfreezedLayers)
        self.unfreezedLayers += self.unfreeze_speed


class UnfreezeCallback(TrainerCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trainer = None

    def set_trainer(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        super().on_epoch_begin(args, state, control, **kwargs)
        self.trainer.unfreeze()


def terminate(msg):
    print(msg)
    exit(1)


def help():
    pass


def tokenize_and_align(examples):
    tokenized_inputs = tokenizer(examples["tokens"], is_split_into_words=True, truncation=True)
    tokenized_inputs["labels"] = align(examples["labels"], tokenized_inputs, special_token_id = -100, first_subtoken_only=True)
    if use_pos:
        tokenized_inputs["pos_ids"] = align(examples["pos_ids"], tokenized_inputs)
    if use_rel:
        tokenized_inputs["rel_ids"] = align(examples["rel_ids"], tokenized_inputs)
    if use_npmi:
        tokenized_inputs["npmi_ids"] = align(examples["npmi_ids"], tokenized_inputs)
    if use_head:
        tokenized_inputs["head_ids"] = align(examples["head_ids"], tokenized_inputs)
    if use_freq:
        tokenized_inputs["freq_ids"] = align(examples["freq_ids"], tokenized_inputs)
    if use_sim:
        tokenized_inputs["sim_ids"] = align(examples["sim_ids"], tokenized_inputs)
    if use_score:
        tokenized_inputs["score_ids"] = align(examples["score_ids"], tokenized_inputs)
    if use_term:
        tokenized_inputs["term_ids"] = align(examples["term_ids"], tokenized_inputs)
    if use_st_imp:
        tokenized_inputs["st_imp_ids"] = align(examples["st_imp_ids"], tokenized_inputs)
    if use_tr_imp:
        tokenized_inputs["tr_imp_ids"] = align(examples["tr_imp_ids"], tokenized_inputs)

    return tokenized_inputs


def align(data, tokenized_inputs, special_token_id=0, first_subtoken_only=False):
    aligned = []
    for i, val in enumerate(data):
        word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to their respective word.
        previous_word_idx = None
        ids = []
        for word_idx in word_ids:  # Set the special tokens to 'special_token_id'.
            if word_idx is None:
                ids.append(special_token_id)
            elif word_idx != previous_word_idx or not first_subtoken_only:  # Only label the first token of a given word.
                ids.append(val[word_idx])
            else:
                ids.append(special_token_id)
            previous_word_idx = word_idx
        aligned.append(ids)
    return aligned


def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def freeze_module(module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module):
    for p in module.parameters():
        p.requires_grad = True


def freeze_encoder(model):
    freeze_module(model.get_encoder())


def unfreeze_encoder(model):
    unfreeze_module(model.get_encoder())


def unfreeze_last_k_layers(model, k):
    encoder_layers = model.get_encoder().layer
    for layer in encoder_layers[:-k]:
        freeze_module(layer)
    for layer in encoder_layers[-k:]:
        unfreeze_module(layer)


def add_param_group(groups, params, lr, weight_decay):
    if params:
        groups.append({
            "params": params,
            "lr": lr,
            "weight_decay": weight_decay
        })


def get_optimizer_for_gradual_unfreezing(model, phase):
    clf_decay, clf_no_decay = [], []
    combiner_decay, combiner_no_decay = [], []
    layernorm = []
    new_emb = []
    pretrained_emb = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            is_no_decay = any(nd in name for nd in ["bias", "LayerNorm.weight"])
            is_classifier = "classifier" in name
            is_combiner = "combiner" in name
            is_new_emb = any(nd in name for nd in tmodel.EXT_EMB)
            is_pretrained_emb = any(
                nd in name for nd in {"word_embeddings", "position_embeddings", "token_type_embeddings"})
            is_layernorm = "embeddings.LayerNorm" in name
            if is_classifier:
                (clf_no_decay if is_no_decay else clf_decay).append(param)
            elif is_combiner:
                (combiner_no_decay if is_no_decay else combiner_decay).append(param)
            elif is_layernorm:
                layernorm.append(param)
            elif is_new_emb:
                new_emb.append(param)
            elif is_pretrained_emb:
                pretrained_emb.append(param)

    groups = []

    # classifier
    lr = {0: 3e-4, 1: 1e-4, 2: 5e-5, 3: 5e-5}[phase]
    if clf_decay:
        add_param_group(groups, clf_decay, lr, weight_decay=0.01)
    if clf_no_decay:
        add_param_group(groups, clf_no_decay, lr, weight_decay=0.0)

    # combiner
    lr = {0: 1e-4, 1: 5e-5, 2: 3e-5, 3: 3e-5}[phase]
    if combiner_decay:
        add_param_group(groups, combiner_decay, lr, weight_decay=0.01)
    if combiner_no_decay:
        add_param_group(groups, combiner_no_decay, lr, weight_decay=0.0)

    # embeddings.LayerNorm
    lr = {0: 0.0, 1: 0.0, 2: 1e-6, 3: 2e-6}[phase]
    if layernorm:
        add_param_group(groups, layernorm, lr, weight_decay=0.0)

    # new embeddings
    lr = {0: 5e-4, 1: 1e-4, 2: 5e-5, 3: 3e-5}[phase]
    add_param_group(groups, new_emb, lr, weight_decay=0.0)

    # pretrained embeddings
    lr = {0: 0.0, 1: 0.0, 2: 1e-6, 3: 2e-6}[phase]
    add_param_group(groups, pretrained_emb, lr, weight_decay=0.0)

    # encoder (LLRD)
    if phase >= 1:
        layers = model.get_encoder().layer
        n = len(layers)
        base_lr = {1: 1e-5, 2: 8e-6, 3: 5e-6}[phase]
        lr_decay = 0.85

        for i, layer in enumerate(layers):
            lr = base_lr * (lr_decay ** (n - i - 1))
            decay, no_decay = [], []
            for name, param in layer.named_parameters():
                is_no_decay = any(nd in name for nd in ["bias", "LayerNorm.weight"])
                (no_decay if is_no_decay else decay).append(param)
            if no_decay:
                add_param_group(groups, no_decay, lr, weight_decay=0.0)
            if decay:
                add_param_group(groups, decay, lr, weight_decay=0.01)
    return torch.optim.AdamW(groups)


def get_optimizer_with_diverse_learning_rates(model):
    no_decay = ["bias", "LayerNorm.weight"]
    new_params = [p for n, p in model.named_parameters() if any(kw in n for kw in tmodel.EXT_EMB)]
    params_decay = [
        p for n, p in model.named_parameters()
        if not any(kw in n for kw in tmodel.EXT_EMB + ["classifier", "combiner"]) and
           not any(kw in n for kw in no_decay)
    ]
    params_no_decay = [
        p for n, p in model.named_parameters()
        if not any(kw in n for kw in tmodel.EXT_EMB + ["classifier", "combiner"]) and
           any(kw in n for kw in no_decay)
    ]
    cls_comb_decay = [
        p for n, p in model.named_parameters()
        if any(kw in n for kw in ["classifier", "combiner"]) and
           not any(kw in n for kw in no_decay)
    ]
    cls_comb_no_decay = [
        p for n, p in model.named_parameters()
        if any(kw in n for kw in ["classifier", "combiner"]) and
           any(kw in n for kw in no_decay)
    ]
    groups = [
        {"params": new_params, "lr": 1e-3, "weight_decay": 0.0},
        {"params": cls_comb_decay, "lr": 1e-3, "weight_decay": 0.01},
        {"params": cls_comb_no_decay, "lr": 1e-3, "weight_decay": 0.0},
        {"params": params_decay, "lr": 2e-5, "weight_decay": 0.01},
        {"params": params_no_decay, "lr": 2e-5, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups)


def create_trainer(phase, data_size):
    training_args = create_trainer_arguments(phase, data_size)
    optimizer = get_optimizer_for_gradual_unfreezing(model, phase)
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None)
    )


def create_trainer_arguments(phase, data_size):
    num_train_epochs = 4
    load_best_model_at_end = False
    if phase == 0:
        num_train_epochs = 3
    elif phase == 3:
        load_best_model_at_end = True,
    steps_per_epoch = math.ceil(data_size / BATCH_SIZE)
    total_training_steps = steps_per_epoch * num_train_epochs
    warmup_steps = int(0.05 * total_training_steps)
    return TrainingArguments(
        output_dir=os.path.join(checkpoints, "phase" + str(phase)),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=num_train_epochs,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        dataloader_pin_memory=dataloader_pin_memory,
        load_best_model_at_end=load_best_model_at_end,
        remove_unused_columns=False
    )


options = "hprfsngvtSTi:z:c:l:m:d:o:"
long_options = ["help", "pos", "rel", "freq", "sim", "npmi", "head", "scores", "terms", "stimp", "trimp",
                "inj=", "freeze=", "classifiers=", "learning_rate=", "model=", "dataset=", "out="]
num_of_classifier_heads = 1
injection_point = "B"   # B - before encoder, A - after encoder
use_pos = False
use_rel = False
use_npmi = False
use_head = False
use_freq = False
use_sim = False
use_score = False
use_term = False
use_st_imp = False
use_tr_imp = False
learning_rate = "diverse"
freeze = "no"
model = None
dataset = None
output_dest = None

try:
    opts, args = getopt.getopt(sys.argv[1:], options, long_options)
    for opt, arg in opts:
        if opt in ("-h", "--help"):
            help()
        elif opt in ("-p", "--pos"):
            use_pos = True
        elif opt in ("-r", "--rel"):
            use_rel = True
        elif opt in ("-n", "--npmi"):
            use_npmi = True
        elif opt in ("-g", "--head"):
            use_head = True
        elif opt in ("-f", "--freq"):
            use_freq = True
        elif opt in ("-s", "--sim"):
            use_sim = True
        elif opt in ("-v", "--scores"):
            use_score = True
        elif opt in ("-t", "--terms"):
            use_term = True
        elif opt in ("-S", "--stimp"):
            use_st_imp = True
        elif opt in ("-T", "--trimp"):
            use_tr_imp = True
        elif opt in ("-i", "--inj"):
            injection_point = arg
        elif opt in ("-z", "--freeze"):
            freeze = arg
        elif  opt in ("-c", "--classifiers"):
            num_of_classifier_heads = int(arg)
        elif opt in ("-l", "--learning_rate"):
            learning_rate = arg
            if learning_rate != "diverse":
                learning_rate = float(learning_rate)
        elif opt in ("-m", "--model"):
            model = arg
        elif opt in ("-d", "--dataset"):
            dataset = arg
        elif opt in ("-o", "--out"):
            output_dest = arg
            os.makedirs(output_dest, exist_ok=True)
            p = os.path.split(output_dest)
            checkpoints = os.path.join(p[0], "checkpoints", p[1])
except getopt.error as err:
    terminate(f"Error: {str(err)}")

if model is None:
    terminate("Model must be specified.")
if dataset is None:
    terminate("Training data must be specified.")
if output_dest is None:
    terminate("Specify the path where trained model will be saved.")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
dataset = load_dataset(dataset)
label_list = dataset["train"].features["labels"].feature.names
id2label = {i: label_list[i] for i in range(len(label_list))}
label2id = {label_list[i]: i for i in range(len(label_list))}
if torch.cuda.is_available():
    dataloader_pin_memory = True
elif torch.backends.mps.is_available():
    dataloader_pin_memory = False
else:
    dataloader_pin_memory = True
seqeval = evaluate.load("seqeval")
early_stopping = EarlyStoppingCallback(
    early_stopping_patience=4,
    early_stopping_threshold=1e-3,
)
config = AutoConfig.from_pretrained(model)
model_type = config.model_type
add_prefix_space = "roberta" in model_type
tokenizer = AutoTokenizer.from_pretrained(model, add_prefix_space=add_prefix_space)
data_collator = DataCollatorForTermExtraction(
    tokenizer=tokenizer,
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
if model_type == "roberta":
    cls = RobertaExtractor
elif model_type == "xlm-roberta":
    cls = XLMRobertaExtractor
else:
    terminate(f"Unsupported model type: {model_type}.")

model = cls.from_pretrained(
    model,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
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
model.restart()

tokenized_data = dataset.map(tokenize_and_align, batched=True)
tokenized_data["train"] = tokenized_data["train"].remove_columns("tokens")
tokenized_data["validation"] = tokenized_data["validation"].remove_columns("tokens")
tokenized_data["test"] = None

data_size = len(tokenized_data["train"])
steps_per_epoch = math.ceil(data_size / BATCH_SIZE)
total_training_steps = steps_per_epoch * NUM_OF_EPOCHS
warmup_steps = int(WARMUP_RATIO * total_training_steps)

if freeze == "4step":
    freeze_encoder(model)
    trainer = create_trainer(0, data_size)
    trainer.train()
    unfreeze_last_k_layers(model, k=2)
    trainer = create_trainer(1, data_size)
    trainer.train()
    unfreeze_last_k_layers(model, k=6)
    trainer = create_trainer(2, data_size)
    trainer.train()
    unfreeze_encoder(model)
    trainer = create_trainer(3, data_size)
    trainer.train()
elif "gradual" in freeze:
    if freeze == "gradual":
        unfreeze_speed = 1
    else:
        unfreeze_speed = 2
    unfreeze_callback = UnfreezeCallback()
    training_args = TrainingArguments(
        output_dir=checkpoints,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        weight_decay=0.01,
        num_train_epochs=NUM_OF_EPOCHS,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        dataloader_pin_memory=dataloader_pin_memory,
        remove_unused_columns=False
    )
    optimizers = (get_optimizer_with_diverse_learning_rates(model), None)
    trainer = FreezeAwareTrainer(
        speed=unfreeze_speed,
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        optimizers=optimizers,
        callbacks=[unfreeze_callback, early_stopping]
    )
    unfreeze_callback.set_trainer(trainer)
    trainer.train()
else:
    if freeze == "yes":
        freeze_encoder(model)
    training_args = TrainingArguments(
        output_dir=checkpoints,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        weight_decay=0.01,
        num_train_epochs=NUM_OF_EPOCHS,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        dataloader_pin_memory=dataloader_pin_memory,
        remove_unused_columns=False
    )
    if learning_rate == "diverse":
        optimizers = (get_optimizer_with_diverse_learning_rates(model), None)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_data["train"],
            eval_dataset=tokenized_data["validation"],
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            optimizers=optimizers,
            callbacks=[early_stopping]
        )
        trainer.train()
    else:
        training_args.learning_rate = learning_rate
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_data["train"],
            eval_dataset=tokenized_data["validation"],
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[early_stopping]
        )
        trainer.train()
trainer.save_model(output_dest)


