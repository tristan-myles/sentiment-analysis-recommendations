# *=============================== Data section ===============================*
# *---------------------------------- Setup -----------------------------------*
library(dplyr)
library(orderly)

orderly_shared_resource("complete_cv_dataset.xlsx")

list_of_countries <- c("DE", "FR", "IT", "NL", "PL", "PT", "ES", "UK")

orderly_artefact(
  description = "Dataset summary and UK search terms",
  c(
    "outputs/tables/tab_1_data_section_dataset_summary.tex",
    "outputs/tables/apx_tab_6_data_section_search_terms_UK.tex"
  )
)

dir.create(file.path("outputs", "tables"),
  recursive = TRUE, showWarnings = FALSE
)
# *----------------------------- Data preparation -----------------------------*
data_df <- readxl::read_xlsx("complete_cv_dataset.xlsx")
data_df <- data_df |> rename(sentiment = Sentiment)

unescape_html <- function(str) {
  xml2::xml_text(xml2::read_html(paste0("<x>", str, "</x>")))
}

data_df$search_term <- unname(sapply(data_df[["search_term"]], unescape_html))
# Unsure why there is an xml tag
data_df$search_term <- gsub(
  'xml:space="preserve">',
  "",
  data_df[["search_term"]]
)
data_df$search_term <- tolower(data_df[["search_term"]])

# *---------------------------------- Tables ----------------------------------*
# Table 1: dataset summary by country
summarise_dataset <- function(df) {
  df |>
    summarise(
      NT = n(),
      ST = n_distinct(search_term),
      Neg = mean(sentiment == -1),
      Neu = mean(sentiment == 0),
      Pos = mean(sentiment == 1)
    )
}

country_summary_df <- data_df |>
  group_by(country) |>
  summarise_dataset() |>
  mutate(
    Language = recode(country,
      DE = "German", FR = "French", IT = "Italian", NL = "Dutch",
      PL = "Polish", PT = "Portuguese", ES = "Spanish", UK = "English"
    ),
    country = factor(country,
      levels = list_of_countries,
      labels = c(
        "Germany", "France", "Italy", "Netherlands",
        "Poland", "Portugal", "Spain", "United Kingdom"
      )
    )
  ) |>
  arrange(country) |>
  mutate(country = as.character(country))

# Total row: pooled over all tweets
total_df <- data_df |>
  summarise_dataset() |>
  mutate(country = "Total", Language = "-")

dataset_summary_tex <- bind_rows(country_summary_df, total_df) |>
  select(Country = country, Language, NT, ST, Neg, Neu, Pos) |>
  xtable::xtable(type = "latex", digits = c(0, 0, 0, 0, 0, 2, 2, 2)) |>
  print(include.rownames = FALSE)

write(dataset_summary_tex,
  file = file.path("outputs", "tables", "tab_1_data_section_dataset_summary.tex")
)

# Appendix Table 6: UK search terms
search_term_tex <- data_df |>
  filter(country == "UK") |>
  distinct(`Search term` = search_term) |>
  xtable::xtable(type = "latex") |>
  print(include.rownames = FALSE)

write(search_term_tex,
  file = file.path("outputs", "tables", "apx_tab_6_data_section_search_terms_UK.tex")
)
# *============================================================================*
