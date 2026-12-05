import asyncio
import argparse
import html
import sys
from pathlib import Path

import pandas as pd
from googletrans import Translator
from tqdm import tqdm

from src.utilities.utilities import timer

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from vaderSentiment_fr.vaderSentiment import SentimentIntensityAnalyzer as FrSIA

sys.path.insert(0, str(Path(__file__).parents[0] / "third_party" / "LeIA"))
sys.path.insert(0, str(Path(__file__).parents[0]/"third_party"/"VADER-Italian-Sentiment"))
sys.path.insert(0, str(Path(__file__).parents[0]/"third_party"/"GerVADER"))

from leia import SentimentIntensityAnalyzer as PtSIA
from vaderSentiment_ita import SentimentIntensityAnalyzer as ItSIA
from vaderSentimentGER import SentimentIntensityAnalyzer as DeSIA

_SOURCE_CLASSES = {'fr': FrSIA, 'pt': PtSIA, 'it': ItSIA, 'de': DeSIA}

THIRD_PARTY_DIR = Path(__file__).parent / "third_party"
# upstream Italian repo ships no emoji file; borrow GerVADER's
_SOURCE_KWARGS = {
    'it': {
        "lexicon_file": str(THIRD_PARTY_DIR / "VADER-Italian-Sentiment" / "Vader_lexicon_ita.txt"),
        "emoji_lexicon": str(THIRD_PARTY_DIR / "GerVADER" / "emoji_utf8_lexicon.txt"),
    },
}

DEFAULT_INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "outputs" / "complete_cv_dataset.xlsx"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_FILENAMES = {
    "translate": "complete_dataset_VADER_translated.csv",
    "source": "complete_dataset_VADER_country_lexicon.csv",
}


async def translate_text(text, src):
    async with Translator() as translator:
        result = await translator.translate(text, src=src, dest='en')
    return result.text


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
        "-m", "--mode", type=str, choices=["translate", "source"], default="translate",
        metavar="\b",
        help="'translate': translate all non-English text to English first, then score "
             "with the English VADER lexicon (default; all 8 countries). "
             "'source': score directly in-language using each country's own VADER "
             "lexicon; restricted to the 4 countries one exists for (de, fr, it, pt).")

    args = parser.parse_args()
    return args


@timer("lexicon_time.csv")
def main(args):
    score_threshold = 0.05
    annotation_df = pd.read_excel(args.input_file, dtype={"tweet_id": str})
    mode = args.mode

    if mode == "source":
        annotation_df = annotation_df[
            annotation_df["country"].str.lower().isin(_SOURCE_CLASSES.keys())].copy()

    en_analyzer = SentimentIntensityAnalyzer()

    source_analyzers = {}
    if mode == 'source':
        source_analyzers = {lang: cls(**_SOURCE_KWARGS.get(lang, {}))
                            for lang, cls in _SOURCE_CLASSES.items()}
    analyzed_text = []
    for i, row in tqdm(annotation_df.iterrows(), total=annotation_df.shape[0]):
        country = row.country.lower()
        text = html.unescape(row.text)
        if country == 'uk' or (mode == 'source' and country in source_analyzers):
            analyzed_text.append(text)
        else:
            text = asyncio.run(translate_text(text, country))
            analyzed_text.append(text)

    annotation_df["analyzed_text"] = analyzed_text

    neg_score = []
    neu_score = []
    pos_score = []
    sentiment = []
    compound_score_list = []
    for i, row in tqdm(annotation_df.iterrows(), total=annotation_df.shape[0]):
        country = row.country.lower()
        tweet = row.analyzed_text

        if mode == 'source' and country in source_analyzers:
            analyzer = source_analyzers[country]
            print(analyzer)
        else:
            analyzer = en_analyzer

        sent_score = analyzer.polarity_scores(tweet)
        neg_score.append(sent_score["neg"])
        neu_score.append(sent_score["neu"])
        pos_score.append(sent_score["pos"])

        compound_score = sent_score["compound"]
        compound_score_list.append(compound_score)
        if compound_score >= score_threshold:
            argmax_sentiment = 2
        elif compound_score <= -score_threshold:
            argmax_sentiment = 0
        else:
            argmax_sentiment = 1
        sentiment.append(argmax_sentiment)

    annotation_df["compound_score"] = compound_score_list
    annotation_df["argmax_sentiment"] = sentiment
    annotation_df["neg_score"] = neg_score
    annotation_df["neu_score"] = neu_score
    annotation_df["pos_score"] = pos_score

    OUTPUT_DIR.mkdir(exist_ok=True)
    annotation_df.to_csv(OUTPUT_DIR / OUTPUT_FILENAMES[mode], index=False)


if __name__ == "__main__":
    ARGS = parse_arguments()
    main(ARGS)
