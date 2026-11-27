import logging
import json
import yaml
from pathlib import Path
import pandas as pd


LOGGER = logging.getLogger(__name__)

FOLD_PROMPTS = {"few_shot", "annotation_few_shot", "annotation_few_shot_long"}
STATIC_PROMPTS = {"zero_shot", "few_shot_static", "annotation", "annotation_long"}


def preprocess(text):
    new_text = []
    for t in text.split(" "):
        t = '@user' if t.startswith('@') and len(t) > 1 else t
        t = 'http' if t.startswith('http') else t
        new_text.append(t)
    return " ".join(new_text)


def get_prompt_dict(file=None):
    if not file:
        file = Path(__file__).parent.joinpath("prompts.yml")
    if file.exists():
        with open(file) as stream:
            try:
                dict = yaml.safe_load(stream)
                return dict
            except yaml.YAMLError as e:
                raise Exception(f"There is an error loading the prompts.yml,"
                                f"\n {e}")
    else:
        raise Exception("No prompts.yml file exists.")


def get_tweet_json():
    file = Path(__file__).parent.joinpath("tweets_per_fold.json")
    if file.exists():
        with open(file) as json_data:
            try:
                prompt_dict_json = json.load(json_data)
                return prompt_dict_json
            except json.JSONDecodeError as e:
                raise Exception(f"There is an error loading the tweets_per_fold.json,"
                            f"\n {e}")
    else:
        raise Exception("No tweets_per_fold.json file exists.")


def update_prompt(prompt, cntry_fold_tweets):
    prompt = prompt.replace("{{NEG_TWEET}}", cntry_fold_tweets["sent_0"])
    prompt = prompt.replace("{{NEU_TWEET}}", cntry_fold_tweets["sent_1"])
    prompt = prompt.replace("{{POS_TWEET}}", cntry_fold_tweets["sent_2"])

    return prompt


def get_tweets(input_df):
    tweet_list = list(input_df.text)
    tweet_list_stripped = [tweet.replace("\n", "") for tweet in tweet_list]

    return tweet_list_stripped


def add_sentiment_to_input(input_df,
                           single_tweet_loop_results,
                           output_filename):
    # make an output folder in the same dir as the script
    output_folder = Path(__file__).parent.joinpath("outputs")
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file_path = output_folder.joinpath(output_filename)

    input_df.insert(input_df.shape[1],
                    "argmax_sentiment",
                    single_tweet_loop_results)

    tweet_ids = input_df["tweet_id"].apply(str)
    input_df = input_df.drop("tweet_id", axis=1)
    input_df.insert(0,
                    "tweet_id",
                    tweet_ids)

    input_df.to_excel(f"{str(output_file_path)}.xlsx", index=False)


def format_prompt_message(tweet):
    return f'### \nTask\n\nTweet: {tweet}\nLabel:\"\"\"'


def get_output_name(input_file_path, model_id,
                    prompt=None,
                    openai=False,
                    english_variant=None,
                    run_num=None,
                    country=None):
    input_stem_name = Path(input_file_path).stem.split('.')[0]
    if openai:
        model_name = model_id
    else:
        model_name = model_id.split("/", 1)[1]

    output_stem_name = input_stem_name + "_" + model_name

    if prompt:
        output_stem_name = output_stem_name + "_" + prompt

    if english_variant:
        output_stem_name = output_stem_name + "_english"

    if run_num is not None:
        output_stem_name = f"{output_stem_name}_RN-{run_num}"

    output_stem_name = output_stem_name + "_" + country

    return output_stem_name


def prompt_process_loop(prompt_class, input_file_path, model_id, english_variant,
                        run_number, process_function, process_function_args,
                        process_function_kwargs={}, openai=False, n_folds = 5,
                        single_fold=None):

    prompt_dict = get_prompt_dict()

    if prompt_class in FOLD_PROMPTS:
        prompt_tweet_dict = get_tweet_json()

    annot_df = pd.read_excel(input_file_path)

    annot_df.text = annot_df.text.apply(lambda x: preprocess(x))

    country_names = {"DE":"Germany", "ES":"Spain", "FR":"France", "IT":"Italy",
                     "NL":"the Netherlands", "PT": "Portugal", "PL": "Poland",
                     "UK": "the United Kingdom"}
    country_list = list(country_names.keys())

    # Same prompt so only need to set once
    if english_variant and (prompt_class in STATIC_PROMPTS):
        uk_prompt = prompt_dict["UK"][prompt_class]


    if single_fold:
        n_folds = 1

    for country in country_list:
        LOGGER.info(f"Country: {country}")
        annot_country_df = annot_df[annot_df["country"] == country]
        tweet_list_stripped = get_tweets(annot_country_df)
        tweet_list_stripped = [format_prompt_message(tweet)
                               for tweet in tweet_list_stripped]

        output_filename = get_output_name(input_file_path,
                                          model_id,
                                          prompt_class,
                                          english_variant=english_variant,
                                          run_num=run_number,
                                          country=country,
                                          openai=openai)

        if prompt_class in FOLD_PROMPTS:
            for fold in range(n_folds):
                if single_fold:
                    fold = single_fold
                # English instructions but country specific tweets
                # Need to reset after each run so fetch every time
                if english_variant:
                    prompt = prompt_dict["UK"][prompt_class]
                else:
                    prompt = prompt_dict[country][prompt_class]

                prompt = prompt.replace("{{COUNTRY}}", country_names[country])
                cntry_fold_tweet_dict = prompt_tweet_dict[country][f"fold_{fold}"]
                output_fold_filename = f"{output_filename}_fold_{fold}"

                prompt = update_prompt(prompt, cntry_fold_tweet_dict)

                single_tweet_loop_results = process_function(*process_function_args,
                                                             tweet_list_stripped=tweet_list_stripped,
                                                             prompt=prompt,
                                                             **process_function_kwargs)
                add_sentiment_to_input(annot_country_df.copy(),
                                       single_tweet_loop_results,
                                       output_fold_filename)
        else:
            if not english_variant:
                prompt = prompt_dict[country][prompt_class]
            else:
                prompt=uk_prompt

            # This will always apply for the UK and only for other countries
            # when doing the english variant
            prompt = prompt.replace("{{COUNTRY}}", country_names[country])

            single_tweet_loop_results = process_function(*process_function_args,
                                                         tweet_list_stripped=tweet_list_stripped,
                                                         prompt=prompt,
                                                         **process_function_kwargs)

            add_sentiment_to_input(annot_country_df.copy(),
                                   single_tweet_loop_results,
                                   output_filename)
