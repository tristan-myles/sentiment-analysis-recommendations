import argparse
import os

import pandas as pd

from src.prompting.utilities import (FOLD_PROMPTS,
                                     STATIC_PROMPTS,
                                     get_prompt_dict,
                                     get_tweet_json,
                                     update_prompt)

def update_save_dict(dict_to_save, country, prompt, ev, fold, prompt_length):
    dict_to_save["country"].append(country)
    dict_to_save["prompt"].append(prompt)
    dict_to_save["ev"].append(ev)
    dict_to_save["fold"].append(fold)
    dict_to_save["prompt_length"].append(prompt_length)


    return dict_to_save


def main(args):
    dict_to_save = {"country":[], "prompt":[], "ev":[], "fold":[],
                    "prompt_length": []}
    prompt_class = args.prompt

    prompt_dict = get_prompt_dict()

    if prompt_class in FOLD_PROMPTS:
        prompt_tweet_dict = get_tweet_json()

    country_list = ["DE", "ES", "FR", "IT", "NL", "PT", "PL", "UK"]

    # Same prompt so only need to set once
    if args.english_variant and (prompt_class in STATIC_PROMPTS):
        prompt = prompt_dict["UK"][prompt_class]

    for country in country_list:
        if prompt_class in FOLD_PROMPTS:
            for fold in range(5):
                # English instructions but country specific tweets
                # Need to reset after each run so fetch every time
                if args.english_variant:
                    prompt = prompt_dict["UK"][prompt_class]
                else:
                    prompt = prompt_dict[country][prompt_class]

                cntry_fold_tweet_dict = prompt_tweet_dict[country][
                    f"fold_{fold}"]
                prompt = update_prompt(prompt, cntry_fold_tweet_dict)
                prompt_len = len(prompt)

                update_save_dict(dict_to_save, country, prompt_class,
                                 args.english_variant, fold, prompt_len)

        else:
            if not args.english_variant:
                prompt = prompt_dict[country][prompt_class]

            prompt_len = len(prompt)

            update_save_dict(dict_to_save, country, prompt_class,
                             args.english_variant, None, prompt_len)

    output_df = pd.DataFrame.from_dict(dict_to_save)
    output_path="prompt_length.csv"
    output_df.to_csv(output_path, mode='a',
                     header=not os.path.exists(output_path),
                     index=False)


def parse_arguments() -> argparse.Namespace:
    """
    Argument parser

    :return: An argparse namespace
    """
    parser = argparse.ArgumentParser("")
    parser.set_defaults(which='base')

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

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    ARGS = parse_arguments()

    main(ARGS)
