library(ggplot2)
library(ggtext)

# *============================= Plotting helpers =============================*
# *--------------------------------- Colours ----------------------------------*
imperial_navy <- rgb(0, 33 / 256, 71 / 256)
imperial_grey <- rgb(235 / 256, 238 / 256, 238 / 256)
imperial_blue <- rgb(0, 62 / 256, 116 / 256)
imperial_light_blue <- rgb(212 / 256, 239 / 256, 252 / 256)
imperial_light_blue_custom <- rgb(185 / 256, 239 / 256, 252 / 256)
tangerine <- rgb(236 / 256, 115 / 256, 0)
lime <- rgb(196 / 256, 214 / 256, 0)
kermit_green <- rgb(102 / 256, 164 / 256, 10 / 256)
dark_green <- rgb(2 / 256, 137 / 256, 59 / 256)
lemon_yellow <- rgb(255 / 256, 216 / 256, 1 / 256)
raspberry <- rgb(145 / 256, 0, 72 / 256)

imperial_blue_new <- rgb(0, 0, 205 / 256)
imperial_blue_alpha <- rgb(0, 0, 205 / 256, 0.5)

khaki <- rgb(240 / 256, 230 / 256, 140 / 256)
violet <- rgb(238 / 256, 130 / 256, 238 / 256)
turquoise <- rgb(64 / 256, 224 / 256, 208 / 256)
salmon <- rgb(250 / 256, 128 / 256, 114 / 256)
pale_green <- rgb(152 / 256, 251 / 256, 152 / 256)
crimson <- rgb(220 / 256, 20 / 256, 60 / 256)
medium_violet_red <- rgb(199 / 256, 21 / 256, 133 / 256)
dark_green <- rgb(0, 100 / 256, 0)
deep_sky_blue <- rgb(0, 191 / 256, 255 / 256)
spring_green <- rgb(0, 255 / 256, 127 / 256)



# my_palette <- c(crimson, imperial_blue, kermit_green)
# my_palette <- c("#FF0000", "#5BBCD6", "#00A08A", "#F2AD00", "#50A45C", "#F98400")
# my_palette <- c("red4", imperial_blue, "green4", "#F2AD00", raspberry)

# my_palette <- c("#FF0000", imperial_blue_new, "#00A08A")
# my_palette <- c("#FF0000", "#5BBCD6", "#50A45C", "#F2AD00")
# my_palette <- c("#FF0000", "#5BBCD6", "#1C8E7A", "#F2AD00")
# my_palette <- c("#FF0000", "#5BBCD6", gtest, "#F2AD00")

# *------------------------------- format plot --------------------------------*
format_gg_plot <- function(ggplot, text_increase=5, strip_increase=5, cpal="default") {
  if(!is.na(cpal)){
    if (cpal == "imp_green"){
      my_palette <- c("#dc143c", "#32CD32")
    }else if (cpal == "imp10"){
      my_palette <- c("#FF6F00", "#7b68ee", "#008080", "#32CD32", "#D6B70A","#dc143c", "#003E74","#00bfff") #"#4b0082"
    }else if (cpal == "imp11"){
      my_palette <- c("#FF6F00", "#7b68ee", "#008080", "#D6B70A", "#003E74","#00bfff","#32CD32") #"#4b0082"
    }else if (cpal == "imp6"){
      my_palette <- c("#dc143c", "#32CD32", "#FF6F00", "#7b68ee", "#D6B70A",
                      "#00bfff", "#ee82ee", "#008080") #"#4b0082"
    }
    else if (cpal == "imp2"){
      my_palette <- c("#FF6F00", "#7b68ee", "#008080", "#D6B70A","#dc143c", "#003E74", "#32CD32","#00bfff") #"#4b0082"
    }else if (cpal=="imp"){
      my_palette <- c("#dc143c", "#003E74", "#32CD32", "#FF6F00","#7b68ee")
    }else{
      my_palette <- c(
        "#dc143c",  # Crimson
        "#003E74",  # imperial blue
        "#32CD32",  # Lime Green
        "#FF6F00", # Orange Red
        "#7b68ee",  # Medium Blue Slate
        "#FFDB58",
        # Not CVD friendly
        #"#3333FF",
        "#00bfff", # Deep Sky Blue
        "#ee82ee",  # Violet
        "#c71585", # Medium Violet Red
        "#000080", # imperial_blue
        "#008080",  # bluish green
        "#00ff7f" # Spring Green
      )
    }

  }

  if (!is.na(cpal)){
    ggplot <- ggplot +
      scale_fill_manual(values=my_palette) +
      scale_colour_manual(values=my_palette)
  }

  formatted_plot <- ggplot +
    theme_bw() +
    theme(
      text = element_text(family = "Lato"),
      legend.position = "top",
      panel.border = element_blank(),
      axis.line = element_line(color = "black"),
      legend.key.size = unit(0.5, "cm"),
      legend.background = element_rect(
        colour = imperial_grey,
        linewidth = 0.4, fill = "white",
        linetype = "solid"
      ),
      panel.grid.major = element_line(colour = imperial_grey, linewidth = 0.3),
      panel.grid.minor = element_line(colour = imperial_grey, linewidth = 0.3),
      plot.margin = margin(10, 30, 10, 10),
      axis.text.x = element_text(size = 15+text_increase),
      axis.title.x = element_text(size = 18+text_increase),
      axis.text.y = element_text(size = 15+text_increase),
      axis.title.y = element_text(size = 18+text_increase),
      legend.title = element_text(size = 18+text_increase, family = "Lato"),
      legend.text = element_text(size = 15+text_increase, family = "Lato"),
      strip.text.x = element_text(size = 15+strip_increase),
      plot.title = element_markdown(size = 20+text_increase, hjust = 0.5),
      plot.subtitle = element_markdown(size=18+text_increase, hjust = 0.5),
      # strip.background = element_rect(colour="black", fill="#F0E68C", linewidth = 1)
      strip.background = element_rect(colour="black", fill="white", linewidth = 1)
    )

  return(formatted_plot)
}

# *----------------------------- Facet labellers ------------------------------*
language_labeller <- as_labeller(c(
  de = "Germany | German",
  fr = "France | French",
  es = "Spain | Spanish",
  it = "Italy | Italian",
  nl = "Netherlands | Dutch",
  pl = "Poland | Polish",
  pt = "Portugal | Portuguese",
  uk = "United Kingdom | English"
))


language_only_labeller <- as_labeller(c(
  DE = "German",
  FR = "French",
  ES = "Spanish",
  IT = "Italian",
  NL = "Dutch",
  PL = "Polish",
  PT = "Portuguese",
  UK = "English"
))

country_labeller <- as_labeller(c(
  DE = "Germany",
  FR = "France",
  ES = "Spain",
  IT = "Italy",
  NL = "Netherlands",
  PL = "Poland",
  PT = "Portugal",
  UK = "United Kingdom",
  Total= "Total"
))

# *============================================================================*

