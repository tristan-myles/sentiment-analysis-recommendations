import argparse
import csv
import os

from dotenv import dotenv_values
from openai import OpenAI
from pathlib import Path
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from functools import partial
import time

import logging.config

from src.prompting.utilities import prompt_process_loop
from src.utilities.utilities import timer

logging_config = Path(__file__).parents[4].joinpath("logging_configuration.ini")
logging_filepath = Path(__file__).parent.joinpath("main.log")
logging.config.fileConfig(fname=logging_config,
                          defaults={'logfilename': logging_filepath},
                          disable_existing_loggers=False)

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)

# Disable verbose imported loggers
logging.getLogger('httpcore.http11').setLevel(logging.WARNING)
logging.getLogger('httpcore.connection').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('openai._base_client').setLevel(logging.WARNING)


def get_results(client, model, tweet_list_stripped, prompt, token_usage_dict,
                **kwargs):

    LOGGER.info(f"Prompt: {prompt}")

    single_tweet_loop_results = []

    with logging_redirect_tqdm(loggers=[LOGGER]):
        for tweet in tqdm(tweet_list_stripped):
            messages = [{"role": "system", "content": prompt},
                        {"role": "user", "content": tweet}]
            # low max tokens since ideally single word reply
            # can use `temperature` argument to change model temp
            response = client.chat.completions.create(model=model,
                                                      messages=messages,
                                                      max_tokens=200,
                                                      seed=3141,
                                                      **kwargs)

            token_usage_dict["prompt_tokens"] += response.usage.prompt_tokens
            token_usage_dict["completion_tokens"] += response.usage.completion_tokens
            token_usage_dict["total_tokens"] += response.usage.total_tokens

            single_tweet_loop_results.append(response.choices[0].message.content)

    single_tweet_loop_results = [result.lower() for result in
                                 single_tweet_loop_results]

    return single_tweet_loop_results


@timer("cgpt_times.csv")
def main(args, secrets):
    openai_auth_token = secrets["OPENAI_AUTH_TOKEN"]
    client = OpenAI(api_key=openai_auth_token)

    token_usage_dict = {"prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0}

    process_function = partial(get_results, token_usage_dict=token_usage_dict)
    process_function_args = [client,
                             args.model_id]

    prompt_process_loop(args.prompt, args.input_file_path, args.model_id,
                        args.english_variant, args.run_number,
                        process_function, process_function_args,
                        openai=True)

    input_dict = vars(args).copy()
    del input_dict["which"]

    keys_list = list(input_dict.keys())
    values_list = list(input_dict.values())

    values_list = [time.strftime("%Y-%m-%d %H:%M:%S"),
                   token_usage_dict["prompt_tokens"],
                   token_usage_dict["completion_tokens"],
                   token_usage_dict["total_tokens"]] + values_list
    values_list = [str(value) for value in values_list]

    output_csv_path = Path(__file__).parent.joinpath("token_usage.csv")

    if not os.path.exists(output_csv_path):
        with open(output_csv_path, mode='w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timestamp",
                             "prompt_tokens",
                             "completion_tokens",
                             "total_tokens",
                             *keys_list])

    with open(output_csv_path, mode='a', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(values_list)


def parse_arguments() -> argparse.Namespace:
    """
    Argument parser

    :return: An argparse namespace
    """
    parser = argparse.ArgumentParser("")
    parser.set_defaults(which='base')

    parser.add_argument("-i", "--input_file_path", type=str,
                        metavar="\b", help="The full input file path and name")

    parser.add_argument(
        "-p", "--prompt", type=str, metavar="\b",
        help="The name of the prompt to use. This assumes that there is a "
             "prompt.yml in same directory as this script.")

    parser.add_argument(
        "-m", "--model_id", type=str, metavar="\b",
        help="The name of the OpenAI model. ")

    parser.add_argument(
        "-ev", "--english_variant",
        default=False, action="store_true",
        help="Whether to use a English variant of the prompt;"
             "the english variant will use english instructions, and,"
             " if it's static, it will use the entire english prompt")

    parser.add_argument(
        "-rn", "--run_number", default=None, type=int,
        help="A mutator to add to the save name marking the run number; "
             "intended to be used to mark the run number when running static "
             "prompts multiple times to measure model stochasticity")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    ARGS = parse_arguments()
    SECRETS = dotenv_values(Path(__file__).parent.joinpath(".env"))

    main(ARGS, SECRETS)
