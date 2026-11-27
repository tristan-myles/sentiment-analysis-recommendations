import argparse
from functools import partial
from glob import glob
import json
import os


import pandas as pd
import numpy as np
import torch

from pathlib import Path
from dotenv import dotenv_values
from datasets import Dataset, DatasetDict
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification,
                          DataCollatorWithPadding,
                          TrainingArguments,
                          Trainer)

import evaluate

from sklearn.metrics import precision_score, recall_score, f1_score

import ray

from src.utilities.utilities import timer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEFAULT_INPUT_FOLDER = Path(__file__).resolve().parents[2] / "data" / "outputs"
CHECKPOINT_FOLDER = Path(__file__).resolve().parent / "trainer_checkpoints"

metric = evaluate.load('f1')


def get_label_mapping(type):
    match type:
        case "id2label":
            return {
                "0": "negative",
                "1": "neutral",
                "2": "positive"}
        case "label2id":
            return {
                "negative": 0,
                "neutral": 1,
                "positive": 2}


def get_model(model_id):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=3,
        id2label=get_label_mapping("id2label"),
        label2id=get_label_mapping("label2id"))

    return model


# Preprocess text (username and link placeholders)
def preprocess(text):
    new_text = []
    for t in text.split(" "):
        t = '@user' if t.startswith('@') and len(t) > 1 else t
        t = 'http' if t.startswith('http') else t
        new_text.append(t)
    return " ".join(new_text)


def tokenize_function(tweet, tokenizer):
    return tokenizer(tweet["text"], truncation=True, max_length=512)


def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)

    return metric.compute(predictions=predictions, references=labels, average="micro")


def manual_evaluate(trainer, dataloader):
    precision = []
    recall = []
    f1 = []
    acc = []

    for batch in dataloader:
        outputs = trainer.predict(**batch)
        scores, y_pred = torch.max(outputs.logits, 1)
        np_y_true = batch["labels"].cpu().numpy()
        np_y_pred = y_pred.cpu().numpy()
        precision.append(precision_score(np_y_true, np_y_pred))
        recall.append(recall_score(np_y_true, np_y_pred))
        f1.append(f1_score(np_y_true, np_y_pred))
        acc.append(np.mean(np_y_pred == np_y_true))

    return precision, recall, f1, acc


def ray_hp_space(trial):
    return {"learning_rate": ray.tune.loguniform(1e-6, 1e-3),
            "per_device_train_batch_size": ray.tune.choice([2, 4, 8, 16, 32, 64]),
            "num_train_epochs": ray.tune.randint(1, 15),
            "seed": 3141
            }


def get_input_df(input_file):
    input_df = pd.read_excel(input_file, index_col=None, header=0,
                             engine='openpyxl')

    input_df.dropna(subset=["text", "Sentiment"], inplace=True)

    input_df["labels"] = input_df["Sentiment"] + 1
    input_df["labels"] = input_df["labels"].astype(int)
    input_df["preprocessed_text"] = input_df.text.apply(lambda x: preprocess(x))

    return input_df


def get_tokenized_dataset(train_df, val_df, tokenize_function_w_tokenizer):
    hf_train_ds = Dataset.from_pandas(train_df[["text", "labels"]],
                                      split="train", preserve_index=False)
    hf_val_ds = Dataset.from_pandas(val_df[["text", "labels"]],
                                    split="validation",
                                    preserve_index=False)

    ds = DatasetDict()

    ds['train'] = hf_train_ds
    ds['validation'] = hf_val_ds

    tokenized_datasets = ds.map(tokenize_function_w_tokenizer, batched=True)
    tokenized_datasets = tokenized_datasets.remove_columns(["text"])
    tokenized_datasets.set_format("torch")

    return(tokenized_datasets)


def parse_arguments() -> argparse.Namespace:
    """
    Argument parser
    """
    parser = argparse.ArgumentParser("")
    parser.set_defaults(which='base')

    parser.add_argument(
        "-i", "--input_folder", type=str, default=str(DEFAULT_INPUT_FOLDER), metavar="\b",
        help="The input folder, this should contain train/val folders with "
             "excel inputs")

    parser.add_argument(
        "-op", "--output_prefix", type=str, metavar="\b",
        help="The prefix to add to the output file names")

    parser.add_argument(
        "-bs", "--batch_size", type=int, metavar="\b",
        help="The batch size")

    parser.add_argument(
        "-ng", "--num_gpus", type=int, metavar="\b",
        help="Number of gpus being used by accelerate")

    parser.add_argument(
        "-nt", "--num_trials", type=int, metavar="\b",
        help="Number of gpus being used by accelerate")

    parser.add_argument(
        "-m", "--model", type=str, metavar="\b",
        help="The name of the hugging face model")

    parser.add_argument(
        "-t", "--temp_folder", type=str, metavar="\b", default=None,
        help="The path to the temp folder to store the temp ray files")

    parser.add_argument(
        "-s", "--save_model", action="store_true",
        default=False, help="Whether to save the final trainer model")

    args = parser.parse_args()
    return args

@timer("train_tune_timer.csv")
def main(args):
    # load model and tokenizer
    MODEL = args.model
    model_name = ARGS.model.rsplit("/", 1)[1]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    get_model_partial = partial(get_model, model_id=args.model)
    # Contains hyperparams and flags for activating different training options
    training_args = TrainingArguments(output_dir=str(CHECKPOINT_FOLDER / model_name),
                                      eval_strategy="epoch",
                                      report_to="wandb",
                                      save_strategy="epoch",
                                      load_best_model_at_end=True,
                                      metric_for_best_model="f1",
                                      seed=3141,
                                      save_total_limit=2)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    tokenize_function_w_tokenizer = partial(tokenize_function,
                                            tokenizer=tokenizer)

    # Assumes that corresponding val and train are sorted in the same order
    train_input_files = sorted(
        [f for f in
         glob(str(Path(args.input_folder).joinpath("train", "*.xlsx")),
              recursive=True)])
    train_dfs = [get_input_df(train_input_file)
                 for train_input_file in train_input_files]

    val_input_files = sorted(
        [f for f in
         glob(str(Path(args.input_folder).joinpath("val", "*.xlsx")),
              recursive=True)])
    val_dfs = [get_input_df(val_input_file)
               for val_input_file in val_input_files]

    results = []

    temp_folder = Path(args.temp_folder)

    storage_path = str(temp_folder.joinpath("ray_results", model_name))
    temp_folder_model = str(temp_folder.joinpath("ray_tmp", model_name[:10]))

    for train_df, val_df in zip(train_dfs, val_dfs):
        if args.temp_folder:
            ray.init(_temp_dir=temp_folder_model,
                     log_to_driver=False)

        tokenized_datasets = get_tokenized_dataset(train_df,
                                                   val_df,
                                                   tokenize_function_w_tokenizer)

        trainer = Trainer(
            model_init=get_model_partial,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets["validation"],
            compute_metrics=compute_metrics,
            data_collator=data_collator
        )

        # Default objective is the sum of all metrics
        # when metrics are provided, so we have to maximize it.
        result = trainer.hyperparameter_search(
            direction="maximize",
            backend="ray",
            hp_space=ray_hp_space,
            n_trials=args.num_trials,
            keep_checkpoints_num=1,
            storage_path=storage_path,
            checkpoint_score_attr="eval_f1"
        )

        results.append(result)
        ray.shutdown()
        os.system(f"find {temp_folder_model} " +
                  "-type d -name session_2* -mmin -10 -exec rm -rf {} +")

    result_dict = {}
    output_df_list = []

    for i, (result, (train_df, val_df)) in enumerate(zip(results,
                                                         zip(train_dfs, val_dfs))):
        tokenized_datasets = get_tokenized_dataset(train_df,
                                                   val_df,
                                                   tokenize_function_w_tokenizer)

        trainer = Trainer(
            model_init=get_model_partial,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets["validation"],
            compute_metrics=compute_metrics,
            data_collator=data_collator
        )

        for n, v in result.hyperparameters.items():
            setattr(trainer.args, n, v)

        trainer.train()

        predictions = trainer.predict(tokenized_datasets["validation"])

        # RayTune uses the last eval F1, but predictions will use the best eval
        # F1 across all epochs which is why >=
        assert round(predictions.metrics["test_f1"], 5) >= round(result.objective, 5), "Trainer f1 does not match RayTune best run"

        # Assumes prediction order is the same as val_df order
        output_df_list.append(pd.DataFrame(
            {"fold": i, "labels": predictions.label_ids,
             "prediction_logit_0": [pred[0] for pred in
                                    predictions.predictions],
             "prediction_logit_1": [pred[1] for pred in
                                    predictions.predictions],
             "prediction_logit_2": [pred[2] for pred in
                                    predictions.predictions],
             "tweet_id": val_df.tweet_id}))

        result_dict[f"fold_{i}"] = {}

        trainer_eval_dict = predictions.metrics
        trainer_eval_dict[
            "best_model_checkpoint"] = trainer.state.best_model_checkpoint
        result_dict[f"fold_{i}"]["evaluate_result"] = trainer_eval_dict

        result_dict[f"fold_{i}"][
            "ray_result"] = result.run_summary.results_df.to_dict()
        result_dict[f"fold_{i}"]["ray_hyperparameters"] = result.hyperparameters

    if args.save_model:
        trainer.save_model(str(CHECKPOINT_FOLDER / (model_name + "_final")))

    output_dir = Path(__file__).parent.joinpath("outputs")
    output_dir.mkdir(exist_ok=True)
    pd.concat(output_df_list).to_csv(
        output_dir.joinpath(f"cv_predictions_{args.output_prefix}.csv"),
        index=False)
    with open(output_dir.joinpath(
            f'cv_per_fold_result_{args.output_prefix}.json'), 'w') as f:
        json.dump(result_dict, f)


if __name__ == "__main__":
    ARGS = parse_arguments()
    SECRETS = dotenv_values(Path(__file__).parent.joinpath(".env"))

    # wandb
    os.environ["WANDB_PROJECT"] = ARGS.model.rsplit("/", 1)[1]
    os.environ["WANDB_WATCH"] = "false"
    os.environ["WANDB_API_KEY"] = SECRETS["WANDB_API_KEY"]

    main(ARGS)
