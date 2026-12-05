# This project uses code snippets from qlora by artidoro
# License: MIT

import argparse
import logging
import os
from datetime import datetime
from functools import partial
from glob import glob
from pathlib import Path
import uuid
import json
import random

import bitsandbytes as bnb

import numpy as np
import pandas as pd
import ray
import torch
import gc

from datasets import Dataset, DatasetDict
from dotenv import dotenv_values
from peft import (LoraConfig,
                  PeftModel,
                  prepare_model_for_kbit_training,
                  get_peft_model)
from ray import tune
from ray.tune.search.optuna import OptunaSearch
from optuna.samplers import TPESampler

from transformers import (AutoTokenizer,
                          AutoModelForCausalLM,
                          BitsAndBytesConfig,
                          set_seed,
                          DataCollatorForLanguageModeling)
from trl import (SFTTrainer,
                 SFTConfig,
                 DataCollatorForCompletionOnlyLM)

from src.utilities.utilities import timer
from src.prompting.utilities import get_prompt_dict

from src.encoders.train_hp_tune.__main__ import preprocess

LOGGER = logging.getLogger(__name__)

DEFAULT_INPUT_FOLDER = Path(__file__).resolve().parents[3] / "data" / "outputs"

logging_config = Path(__file__).parents[5].joinpath("logging_configuration.ini")
logging_filepath = Path(__file__).parent.joinpath("main.log")
logging.config.fileConfig(fname=logging_config,
                          defaults={'logfilename': logging_filepath},
                          disable_existing_loggers=False)

logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("filelock").setLevel(logging.WARNING)
logging.getLogger("git").setLevel(logging.WARNING)
logging.getLogger("accelerate").setLevel(logging.WARNING)


def get_country_label_mapping():
        country_dict = ({
            "UK": {0: "NEGATIVE",
                   1: "NEUTRAL",
                   2: "POSITIVE"},
            "PT": {0: "NEGATIVO",
                   1: "NEUTRO",
                   2: "POSITIVO"},
            "PL": {0: "NEGATYWNY",
                   1: "NEUTRALNY",
                   2: "POZYTYWNY"},
            "DE": {0: "NEGATIV",
                   1: "NEUTRAL",
                   2: "POSITIV"},
            "IT": {0: "NEGATIVO",
                   1: "NEUTRO",
                   2: "POSITIVO"},
            "FR": {0: "NÉGATIF",
                   1: "NEUTRE",
                   2: "POSITIF"},
            "ES": {0: "NEGATIVO",
                   1: "NEUTRO",
                   2: "POSITIVO"},
            "NL": {0: "NEGATIEF",
                   1: "NEUTRAAL",
                   2: "POSITIEF"
                   }
        })

        return country_dict

def get_messages(data, tokenizer, model_class, response_template):
    match model_class:
        case "mistral":
            chat_template = [
                {"role": "user", "content": data["prompt"]},
                {"role": "assistant", "content": "Please provide your tweet."},
                {"role": "user", "content": data["text"]},
                {"role": "assistant",
                 "content": response_template+" "+data["labels"]}]
        case "llama":
            chat_template = [
                {"role": "system", "content": data["prompt"]},
                {"role": "user", "content": data["text"]},
                {"role": "assistant",
                 "content": response_template+" "+data["labels"]}]
        case _:
            raise ValueError(f"Model class not found")

    data["text"] = tokenizer.apply_chat_template(
        chat_template, tokenize=False,
        date_string=datetime.now().strftime('%d %B %Y'))

    del data["prompt"]
    del data["labels"]

    return data


def get_input_df(input_file, prompt, prompt_dict, label_dict,
                 english_variant):
    input_df = pd.read_excel(input_file, index_col=None, header=0,
                             engine='openpyxl')
    input_df.dropna(subset=["text", "Sentiment"], inplace=True)

    input_df["labels"] = input_df["Sentiment"] + 1

    if english_variant:
        country_list = ["UK"] * len(input_df)
    else:
        country_list = input_df["country"]

    input_df["labels"] = [
        label_dict[country][sent] for sent, country in
        zip((input_df["Sentiment"] + 1), country_list) ]

    if prompt == "all":
        prompts = ["few_shot_static", "annotation", "zero_shot"]
        prompts = [random.choice(prompts) for _ in
                        range(len(country_list))]
    else:
        prompts = [prompt] * len(country_list)

    input_df["prompt"] = [prompt_dict[country][prmpt]
                          for country, prmpt in zip(country_list, prompts)]

    input_df["text"] = input_df.text.apply(lambda x: preprocess(x))

    return input_df[["text", "labels", "prompt"]]


def get_formatted_dataset(train_df, val_df, get_messages):
    hf_train_ds = Dataset.from_pandas(train_df[["text", "labels", "prompt"]],
                                      split="train", preserve_index=False)
    hf_val_ds = Dataset.from_pandas(val_df[["text", "labels", "prompt"]],
                                    split="validation",
                                    preserve_index=False)

    ds = DatasetDict()

    ds['train'] = hf_train_ds
    ds['validation'] = hf_val_ds

    tokenized_datasets = ds.map(get_messages)

    return (tokenized_datasets)


def log_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_params /= 2

    LOGGER.info(f"trainable params: {trainable_params} || "
                f"all params: {all_param} || "
                f"trainable: {round(trainable_params / all_param, 2)}")


def add_fold_and_write(df, fold, filename):
    df["fold"] = fold

    if not Path(filename).exists():
        df.to_csv(filename, header='column_names', index=False)
    else:
        df.to_csv(filename, mode='a', header=False, index=False)


def compute_metrics(eval_preds, tokenizer):
    preds, labels = eval_preds

    if isinstance(preds, tuple):
        preds = preds[0]

    # Replace -100 in the preds as we can't decode them
    labels = labels[..., 1:]
    preds = preds[..., :-1]

    mask = labels != -100

    correct_predictions = (preds == labels) & mask
    total_tokens = mask.sum(axis=1)
    accuracy = correct_predictions.sum(axis=1)/total_tokens
    accuracy = accuracy.mean()


    # Decode generated summaries into text
    preds = preds * mask
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    preds = np.where(preds != 0, preds, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    final_pred = [pred.strip() for pred in decoded_preds]

    # Replace -100 in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    # Decode reference summaries into text
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    final_labels = [label.strip() for label in decoded_labels]

    word_accuracy = sum([label==pred for pred, label
                         in zip(final_labels, final_pred)])/len(decoded_labels)

    return {"word_accuracy": word_accuracy, "custom_token_accuracy": accuracy}


def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
         logits = logits[0]
    return logits.argmax(dim=-1)


def instantiate_and_train_model(config, processed_datasets, model_id,
                                new_model, tokenizer, collator, fold_number,
                                prompt_name, packing,
                                metric_for_best_model):
    LOGGER.info("Training model with the following config: %s", config)

    if metric_for_best_model=="eval_loss":
        token_compute_metrics = None
        preprocess_logits_for_metrics_func = None
    else:
        token_compute_metrics = partial(compute_metrics, tokenizer=tokenizer)
        preprocess_logits_for_metrics_func = preprocess_logits_for_metrics

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={'': torch.cuda.current_device()},
        temperature=config["temperature"],
        do_sample=True)

    model.resize_token_embeddings(len(tokenizer))
    model.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model,
                                            use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
        modules_to_save=["lm_head", "embed_token"])

    peft_model = get_peft_model(model, peft_config)
    log_trainable_parameters(peft_model)

    # Hyperparamter
    training_arguments = SFTConfig(
        packing=packing,
        eval_packing=packing,
        output_dir=new_model + f"_fold_{fold_number}_{prompt_name}",
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_train_batch_size"],
        optim="paged_adamw_32bit",
        max_grad_norm=0.3,
        weight_decay=0,  # uses lora_dropout instead
        num_train_epochs=config["num_train_epochs"],
        eval_strategy="epoch",
        eval_steps=1,
        learning_rate=config["learning_rate"],
        lr_scheduler_type="linear",
        warmup_ratio=0.03,
        logging_steps=1,
        logging_strategy="epoch",
        bf16=True,
        group_by_length=True,
        dataset_text_field="text",
        report_to="wandb",
        metric_for_best_model=metric_for_best_model,
        save_total_limit=2,
        save_strategy="epoch",
        load_best_model_at_end=True,
        disable_tqdm=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': True},
        gradient_accumulation_steps = 16
    )

    # Setting sft parameters
    trainer = SFTTrainer(
        model=peft_model,
        train_dataset=processed_datasets["train"],
        eval_dataset=processed_datasets["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_arguments,
        data_collator=collator,
        compute_metrics=token_compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics_func
    )

    trainer.train()

    return trainer


def get_objective(config,
                  processed_datasets,
                  model_id,
                  new_model,
                  tokenizer,
                  data_collator,
                  fold_number,
                  prompt_name,
                  storage_path,
                  packing,
                  metric_for_best_model):
    trainer = instantiate_and_train_model(config, processed_datasets,
                                          model_id, new_model, tokenizer,
                                          data_collator, fold_number,
                                          prompt_name, packing,
                                          metric_for_best_model)

    result = {"score": trainer.state.best_metric}

    join_str = uuid.uuid4().hex[:6].upper()
    model_folder = Path(storage_path).joinpath(f"{new_model}_fold_{fold_number}",
                                               "saved_model_adpaters")
    model_folder.mkdir(parents=True, exist_ok=True)
    adapter_path = model_folder.joinpath(f"{join_str}_{round(trainer.state.best_metric,2)}")

    LOGGER.info(f"Save the best model "
                f"({metric_for_best_model}: {round(trainer.state.best_metric, 2)}) "
                f"here: {adapter_path}")

    trainer.model.save_pretrained(adapter_path)

    tune.report(result,
                checkpoint=tune.Checkpoint.from_directory(adapter_path))

    return result


def parse_arguments() -> argparse.Namespace:
    """
     Argument parser

    :return: An argparse namespace
    """
    parser = argparse.ArgumentParser("")
    parser.set_defaults(which='base')

    parser.add_argument(
        "-i", "--input_folder", type=str, default=str(DEFAULT_INPUT_FOLDER), metavar="\b",
        help="The input folder, this should contain train/val folders with "
             "excel inputs")

    parser.add_argument(
        "-m", "--model", type=str, metavar="\b",
        help="The name of the hugging face model")

    parser.add_argument(
        "-mc", "--model_class", type=str,
        choices={"mistral", "llama"},
        help="The prompting model class in lower case, please see the "
             "available options")

    parser.add_argument(
        "-p", "--prompt", type=str, metavar="\b",
        help="The name of the prompt to use. This assumes that there is a "
             "prompt.yml in same directory as this script.")

    parser.add_argument(
        "-ev", "--english_variant",
        default=False, action="store_true",
        help="Whether to use a English variant of the prompt;"
             "the english variant will use english instructions, and,"
             " if it's static, it will use the entire english prompt")

    parser.add_argument(
        "-ng", "--num_gpus", type=int, metavar="\b",
        help="Number of gpus to be used by ray")

    parser.add_argument(
        "-nc", "--num_cpus", type=int, metavar="\b",
        help="Number of cpus to be used by ray")

    parser.add_argument(
        "-nt", "--num_trials", type=int, metavar="\b",
        help="Number of trials to run per fold")

    parser.add_argument(
        "-t", "--temp_folder", type=str, metavar="\b", default=None,
        help="The path to the temp folder to store the temp ray files")

    parser.add_argument(
        "-lmc", "--lm_collator", action="store_true",
        default=False,
        help="Whether to use DataCollatorForLanguageModeling or "
             "DataCollatorForCompletionOnlyLM (default)")

    args = parser.parse_args()
    return args

def clear_hardwares():
    torch.clear_autocast_cache()
    torch.cuda.ipc_collect()
    torch.cuda.empty_cache()
    gc.collect()


@timer("llm_lora_tune.csv")
def main(args):
    # sets seed helper from transformers that sets the seed for np, random,
    # torch, and tf (if necessary)
    set_seed(3141)

    # load model and tokenizer
    model_id = args.model
    model_name = model_id.rsplit("/", 1)[1]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    new_model = model_name + "_fine-tuned"

    prompt_dict = get_prompt_dict()
    label_dict = get_country_label_mapping()

    # Combined PEFT and SFTConfig(/Trainer Arg) hyperparameters
    search_space = {"learning_rate": tune.uniform(1e-9, 1e-5),
                    "per_device_train_batch_size": tune.choice([2, 4, 8]),
                    "num_train_epochs": tune.randint(5, 15),
                    "lora_dropout": tune.choice([0.0, 0.05, 0.1]),
                    "temperature": tune.uniform(0, 1),
                    "lora_alpha": tune.choice([8, 16, 32, 64, 128, 256]),
                    "lora_r": tune.choice([8, 16, 32, 64, 128, 256])}

    # \n provides context for consistent tokenization
    response_template = "\n ### ANSWER:"

    get_messages_w_mc_tokenizer = partial(get_messages,
                                          model_class=args.model_class,
                                          tokenizer=tokenizer,
                                          response_template=response_template)

    if args.lm_collator:
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
        packing=True
        metric_for_best_model="eval_loss"
        mode="min"
    else:
        # Skip the first two tokens which provide context, ' ' does not add an
        # extra token
        response_template_ids = tokenizer.encode(response_template,
                                                 add_special_tokens=False)[2:]
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template_ids,
            tokenizer=tokenizer,
            mlm=False,
            padding_free=False)
        packing=False
        metric_for_best_model="eval_word_accuracy"
        mode="max"


    # Assumes that corresponding val and train are sorted in the same order
    train_input_files = sorted(
        [f for f in
         glob(str(Path(args.input_folder).joinpath("train", "*.xlsx")),
              recursive=True)])
    train_dfs = [get_input_df(train_input_file, args.prompt,
                              prompt_dict, label_dict, args.english_variant)
                 for train_input_file in train_input_files]

    val_input_files = sorted(
        [f for f in
         glob(str(Path(args.input_folder).joinpath("val", "*.xlsx")),
              recursive=True)])
    val_dfs = [get_input_df(val_input_file, args.prompt,
                            prompt_dict, label_dict, args.english_variant)
               for val_input_file in val_input_files]

    temp_folder = Path(args.temp_folder)

    temp_folder_model = str(temp_folder.joinpath("ray_tmp",
                                                 model_name[:10]))

    if args.english_variant:
        prompt_name = args.prompt + "_english"
    else:
        prompt_name = args.prompt

    storage_path = str(temp_folder.joinpath("ray_results", model_name+"_"+prompt_name))
    reporter = tune.CLIReporter(max_report_frequency=180)

    for fold, (train_df, val_df) in enumerate(zip(train_dfs, val_dfs)):
        LOGGER.info(f"Starting trial for fold {fold}")

        if args.temp_folder:
            ray_temp_dir = temp_folder_model + f"fold_{fold}"
            LOGGER.info(f"Storing ray trial in {ray_temp_dir}")
            ray.init(_temp_dir=ray_temp_dir,
                     log_to_driver=True)

        processed_datasets = get_formatted_dataset(train_df,
                                                   val_df,
                                                   get_messages_w_mc_tokenizer)
        # Get formatted dataset
        objective = partial(get_objective,
                            processed_datasets=processed_datasets,
                            model_id=model_id,
                            new_model=new_model,
                            tokenizer=tokenizer,
                            data_collator=data_collator,
                            fold_number=fold,
                            storage_path=storage_path,
                            prompt_name=prompt_name,
                            packing=packing,
                            metric_for_best_model=metric_for_best_model)

        tuner = tune.Tuner(tune.with_resources(objective,
                                               resources={"cpu": args.num_cpus,
                                                          "gpu": args.num_gpus}),
                           param_space=search_space,
                           tune_config=ray.tune.TuneConfig(
                               search_alg=OptunaSearch(metric="score",
                                                       mode=mode,
                                                       sampler=TPESampler()),
                               num_samples=args.num_trials),
                           run_config=ray.tune.RunConfig(
                               name=f"{new_model}_fold_{fold}",
                               storage_path=storage_path,
                               progress_reporter=reporter,
                               checkpoint_config=ray.train.CheckpointConfig(
                               num_to_keep=1,
                               checkpoint_score_attribute=metric_for_best_model,
                               checkpoint_score_order=mode)))

        results = tuner.fit()

        add_fold_and_write(results.get_dataframe(), fold,
                           f"{model_name}_all_fold.csv")

        best_results = results.get_best_result(metric="score", mode=mode)

        add_fold_and_write(best_results.metrics_dataframe, fold,
                           f"{model_name}_best_fold.csv")

        with open(Path(storage_path).joinpath(
                f"{new_model}_fold_{fold}", "best_config.json"), 'w') as f:
            json.dump(best_results.config, f)

        with open(Path(storage_path).joinpath(
                f"{new_model}_fold_{fold}", "best_metrics.json"), 'w') as f:
            json.dump(best_results.metrics, f)

        LOGGER.info(f"Saved the best model "
                    f"({metric_for_best_model}:"
                    f" {round(best_results.metrics['score'], 2)}) "
                    f"here: {best_results.checkpoint.path}")

        del tuner
        del objective
        clear_hardwares()
        ray.shutdown()


if __name__ == "__main__":
    ARGS = parse_arguments()
    SECRETS = dotenv_values(Path(__file__).parent.joinpath(".env"))

    # wandb
    english_suffix = ""
    if ARGS.english_variant:
        english_suffix = "_english"

    os.environ["WANDB_PROJECT"] = ARGS.model.rsplit("/", 1)[1] + "_" + ARGS.prompt + english_suffix
    os.environ["WANDB_WATCH"] = "false"
    os.environ["WANDB_API_KEY"] = SECRETS["WANDB_API_KEY"]

    # huggingface
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"

    # RayTune
    # Use the old RayTune output to control cli report freq
    os.environ["RAY_AIR_NEW_OUTPUT"] = "0"

    main(ARGS)
