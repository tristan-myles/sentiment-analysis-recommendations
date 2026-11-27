import argparse
from functools import partial
from pathlib import Path
import itertools

import pandas as pd
import numpy as np
import torch

from accelerate import Accelerator
from datasets import Dataset, DatasetDict
from scipy.special import softmax
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification,
                          DataCollatorWithPadding)

from src.utilities.utilities import timer

DEFAULT_INPUT_FILE = Path(__file__).resolve().parents[2] / "data" / "outputs" / "complete_cv_dataset.xlsx"
OUTPUT_DIR = Path(__file__).parent / "outputs"


def preprocess(text):
    new_text = []
    for t in text.split(" "):
        t = '@user' if t.startswith('@') and len(t) > 1 else t
        t = 'http' if t.startswith('http') else t
        new_text.append(t)
    return " ".join(new_text)


def tokenize_function(tweet, tokenizer, **kwargs):
    return tokenizer(tweet["text"], **kwargs)


def parse_arguments() -> argparse.Namespace:
    """
    Argument parser
    """
    parser = argparse.ArgumentParser("")
    parser.set_defaults(which='base')

    parser.add_argument(
        "-i", "--input_file", type=str, default=str(DEFAULT_INPUT_FILE), metavar="\b",
        help="The input file (excel) format to use for evaluation")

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
        "-m", "--model", type=str, metavar="\b",
        help="The name of the hugging face model")

    parser.add_argument(
        "-ft", "--fine_tuned", type=str, metavar="\b",
        help="The path to a fine-tuned model")

    parser.add_argument(
        "-ml", "--max_length", type=int, default=512,  metavar="\b",
        help="The tokenizer max length - the default is 512")


    args = parser.parse_args()
    return args

@timer("encoders.csv")
def main(args):
    # prep data
    input_df = pd.read_excel(args.input_file, index_col=None, header=0,
                             engine='openpyxl')

    input_df.dropna(subset=["text"], inplace=True)
    input_df["preprocessed_text"] = input_df.text.apply(lambda x: preprocess(x))

    # load model and tokenizer
    TOKENIZER = args.model

    if args.fine_tuned:
        MODEL = args.fine_tuned
    else:
        MODEL = args.model

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    # PT
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)

    # Prep HF dataset and dataloader
    data = input_df.copy()
    full_ds = Dataset.from_pandas(data[["text"]])

    ds = DatasetDict()
    ds['full'] = full_ds

    tokenize_function_w_tokenizer = partial(tokenize_function,
                                            tokenizer=tokenizer,
                                            truncation=True,
                                            max_length=args.max_length)
    tokenized_datasets = ds.map(tokenize_function_w_tokenizer, batched=True)
    tokenized_datasets = tokenized_datasets.remove_columns(["text"])
    tokenized_datasets.set_format("torch")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Evaluating so no need to shuffle
    dataloader = DataLoader(
        tokenized_datasets["full"], shuffle=False, batch_size=args.batch_size,
        collate_fn=data_collator
    )

    # Accelerator
    accelerator = Accelerator()
    dataloader, model = accelerator.prepare(dataloader, model)

    # Get results
    predictions = []
    with torch.no_grad():
        for batch in tqdm(dataloader):
            outputs = model(**batch)
            predictions.append(outputs["logits"])

    accelerator.wait_for_everyone()
    predictions = accelerator.gather(predictions)

    if accelerator.is_local_main_process:
        predictions_all = list(itertools.chain.from_iterable(
            [pred.cpu().numpy() for pred in predictions]))
        predictions_all = np.array(predictions_all)
        predictions_all = predictions_all.reshape(len(predictions_all), 3)
        predictions_all = predictions_all[:len(input_df), ]

        scores_vec = []
        sentiment = []
        neg_score = []
        neu_score = []
        pos_score = []
        for pred in predictions_all:
            scores_vec.append(softmax(pred))
            sentiment.append(pred.argmax())
            neg_score.append(pred[0])
            neu_score.append(pred[1])
            pos_score.append(pred[2])

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(scores_vec).to_csv(OUTPUT_DIR.joinpath(args.output_prefix + "sentiment_scores_only.csv"),
                                        index=False)

        input_df["argmax_sentiment"] = sentiment
        input_df["neg_score"] = neg_score
        input_df["neu_score"] = neu_score
        input_df["pos_score"] = pos_score

        input_df.to_csv(OUTPUT_DIR.joinpath(args.output_prefix + "input_with_sentiment.csv"),
                        index=False)


if __name__ == "__main__":
    ARGS = parse_arguments()
    main(ARGS)
