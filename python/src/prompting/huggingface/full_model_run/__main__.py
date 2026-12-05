import argparse
from pathlib import Path

import torch
import transformers
import peft
from dotenv import dotenv_values
from huggingface_hub import login
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import logging.config
import pandas as pd

from src.prompting.utilities import (add_sentiment_to_input,
                                     prompt_process_loop)

from src.utilities.utilities import timer

logging_config = Path(__file__).parents[5].joinpath("logging_configuration.ini")
logging_filepath = Path(__file__).parent.joinpath("main.log")
logging.config.fileConfig(fname=logging_config,
                          defaults={'logfilename': logging_filepath},
                          disable_existing_loggers=False)

LOGGER = logging.getLogger(__name__)


def create_pipeline(model_id, **kwargs):
    pipeline = transformers.pipeline(
        "text-generation",
        model=model_id,
        device_map="auto",
        **kwargs)

    return pipeline


def get_params(model_class, pipeline):
    match model_class:
        case "mistral":
            return {
                "max_new_tokens": 256,
                "pad_token_id": pipeline.tokenizer.eos_token_id
            }
        case "llama":
            return {
                "max_new_tokens": 256,
                "eos_token_id": [pipeline.tokenizer.eos_token_id,
                                 pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                "do_sample": True,
                "temperature": 0.1,
                "top_p": 0.9,
                "pad_token_id": pipeline.tokenizer.eos_token_id
            }


def get_messages(model_class, prompt, tweet):
    match model_class:
        case "mistral":
            return [
             {"role": "user", "content": prompt},
             {"role": "assistant", "content": "Please provide your tweet."},
             {"role": "user", "content": tweet}]
        case "llama":
            return [
                {"role": "system", "content": prompt},
                {"role": "user", "content": tweet}]
        case _:
            raise ValueError(f"Model class not found")


def get_results(pipeline, model_class, tweet_list_stripped, prompt, **kwargs):
    LOGGER.info(f"Prompt: {prompt}")

    single_tweet_loop_results = []

    with logging_redirect_tqdm(loggers=[LOGGER]):
        for tweet in tqdm(tweet_list_stripped):
            messages = get_messages(model_class, prompt, tweet)
            outputs = pipeline(
                messages,
                **kwargs)

            single_tweet_loop_results.append(
                outputs[0]["generated_text"][-1]["content"])

    single_tweet_loop_results = [result.lower() for result in
                                 single_tweet_loop_results]

    return single_tweet_loop_results


def process_single_prompt(pipeline,
                          model_class,
                          prompt,
                          pipeline_params,
                          tweet_list_stripped,
                          annot_df,
                          output_filename):
    single_tweet_loop_results = get_results(pipeline,
                                            model_class,
                                            prompt,
                                            tweet_list_stripped,
                                            **pipeline_params)

    add_sentiment_to_input(annot_df, single_tweet_loop_results, output_filename)


@timer("hf_times.csv")
def main(args, secrets):
    hf_auth_token = secrets["HF_AUTH_TOKEN"]
    login(token=hf_auth_token)

    pipeline_params = {}
    if args.model_class == "llama":
        # Need a pipeline to get the tokenizer
        pipeline = create_pipeline(model_id=args.model_id,
                                   model_kwargs={"torch_dtype": torch.bfloat16})
        pipeline_params = get_params(args.model_class, pipeline)
    elif args.model_class == "mistral":
        pipeline = create_pipeline(model_id=args.model_id)
        pipeline_params = get_params(args.model_class, pipeline)

    if args.adapter_path:
        bnb_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
        )

        base_model = transformers.AutoModelForCausalLM.from_pretrained(
                args.model_id, return_dict=True, device_map="auto", token="",
                quantization_config=bnb_config)

        model = peft.PeftModel.from_pretrained(base_model, args.adapter_path)
        model = model.merge_and_unload()

        best_results_df = pd.read_csv(args.best_results_file_path)
        temperature = best_results_df[
            best_results_df.fold==args.fold]["config/temperature"][args.fold]

        pipeline_params["temperature"] = temperature
        pipeline_params["do_sample"] = True
        pipeline_params.pop("top_p", None)
        del base_model
    else:
        model=args.model_id

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id)
    pipeline_params["tokenizer"] = tokenizer
    pipeline = create_pipeline(model, **pipeline_params)

    process_function = get_results
    process_function_args = [pipeline,
                             args.model_class]

    if args.fold is not None:
        n_folds = 1
        single_fold = args.fold
    else:
        n_folds = 5
        single_fold = None

    prompt_process_loop(args.prompt, args.input_file_path, args.model_id,
                        args.english_variant, args.run_number,
                        process_function, process_function_args,
                        pipeline_params, n_folds=n_folds,
                        single_fold=single_fold)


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
        help="The name of the hugging face model. "
             "This should be an instruct model.")

    parser.add_argument(
        "-mc", "--model_class",  type=str,
        choices={"mistral", "llama"},
        help="The prompting model class in lower case, please see the "
             "available options")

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

    parser.add_argument(
        "-f", "--fold", default=None, type=int,
        help="")

    parser.add_argument(
        "-ap", "--adapter_path", default=None, type=str,
        help="")

    parser.add_argument("-br", "--best_results_file_path",
                        default=None, type=str, help="")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    ARGS = parse_arguments()
    SECRETS = dotenv_values(Path(__file__).parent.joinpath(".env"))

    main(ARGS, SECRETS)
