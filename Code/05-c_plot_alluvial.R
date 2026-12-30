#!/usr/bin/env Rscript
# Alluvial Diagram: Community Evolution using ggalluvial
# =======================================================
# Usage: Rscript 05-c_plot_alluvial.R <Event_Name>
# Example: Rscript 05-c_plot_alluvial.R 1987_Black_Monday

# 1. Define a local user library path
user_lib <- Sys.getenv("R_LIBS_USER")
if (user_lib == "") {
  user_lib <- "~/R/library"
}
if (!dir.exists(user_lib)) {
  dir.create(user_lib, recursive = TRUE)
}
.libPaths(c(user_lib, .libPaths()))

# 2. Install packages if missing
required_packages <- c("ggplot2", "ggalluvial", "dplyr", "readr", "scales")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) {
  cat("Installing missing packages into", user_lib, ":\n", paste(new_packages, collapse=", "), "\n")
  install.packages(new_packages, repos="https://cloud.r-project.org", lib=user_lib, quiet=TRUE)
}

# 3. Load libraries
suppressPackageStartupMessages({
  library(ggplot2)
  library(ggalluvial)
  library(dplyr)
  library(readr)
  library(scales)
})

# 4. Get Event Name from Command Line Arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) {
  stop("Please provide an event name. Usage: Rscript 05-c_plot_alluvial.R <Event_Name>")
}
event_name <- args[1]

# Format title name (replace underscores with spaces)
title_name <- gsub("_", " ", event_name)

out_dir <- "Data/R05-b_alluvial"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
csv_file <- file.path(out_dir, paste0("alluvial_data_", event_name, ".csv"))

if (!file.exists(csv_file)) {
  stop(paste("CSV file not found:", csv_file))
}

# 5. Read the data exported by Python
cat("Loading data for", title_name, "...\n")
df <- read_csv(csv_file, show_col_types = FALSE)

# 6. Data Formatting
df$Date <- as.Date(df$Date)
df$Cluster <- factor(df$Cluster, levels = paste0("C", 10:1))

color_mapping <- unique(df[, c("Lineage_ID", "Lineage_Color")])
color_vector <- setNames(color_mapping$Lineage_Color, color_mapping$Lineage_ID)

date_range <- seq(min(df$Date), max(df$Date), by = "day")

min_date <- min(df$Date)
max_date <- max(df$Date)

# ── DYNAMIC WIDTH CALCULATION ──
# Scale the physical PDF width based on the number of trading days.
# This ensures stock names fit inside the bars even for long events like COVID.
num_trading_days <- length(unique(df$Date))
plot_width_inches <- max(16, num_trading_days * 0.7) # At least 16", or 0.7" per trading day
bar_width <- 0.9 # Use 90% of the day-slot for the bar width

cat("Event spans", num_trading_days, "trading days. Using plot width:", plot_width_inches, "inches.\n")

# 7. Build the Base Plot
cat("Building base plot...\n")
p_base <- ggplot(df, 
            aes(x = Date, 
                stratum = Cluster, 
                alluvium = Stock_Index, 
                fill = Lineage_ID, 
                color = Lineage_ID)) +
  geom_flow(stat = "alluvium", width = bar_width, linewidth = 0.1) +
  geom_stratum(width = bar_width, color = "black", linewidth = 0.3) +
  scale_fill_manual(values = color_vector, guide = "none") +
  scale_color_manual(values = color_vector, guide = "none") +
  scale_x_date(
    limits = c(min(date_range), max(date_range)),
    date_labels = "%b %d",
    date_breaks = "7 days",
    date_minor_breaks = "1 day",
    expand = expansion(mult = 0.02)
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid.major.x = element_line(color = "grey90", linewidth = 0.3),
    panel.grid.minor.x = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.title = element_text(face = "bold", hjust = 0.5)
  ) +
  labs(
    title = paste("Daily Community Evolution:", title_name),
    x = "Calendar Date",
    y = "Number of Stocks",
    fill = "Community Lineage"
  )

# 8. Extract STOCK NAME positions
cat("Extracting stock positions inside strata...\n")
p_calc_stocks <- p_base + geom_text(stat = "alluvium", aes(label = Stock_Name))
built_stocks <- ggplot_build(p_calc_stocks)
stock_data <- built_stocks$data[[3]] 
stock_data$x_date <- as.Date(stock_data$x, origin = "1970-01-01")

text_stocks <- stock_data %>%
  filter(x_date %in% unique(df$Date)) %>%
  filter(x_date != min_date, x_date != max_date) %>%
  select(x_date, y, label) %>%
  rename(x = x_date, stock_name = label)

# 9. Extract C1-C10 CLUSTER LABELS (Leftmost axis only)
cat("Extracting cluster label positions...\n")
p_calc_clusters <- p_base + geom_text(stat = "stratum", aes(label = after_stat(stratum)))
built_clusters <- ggplot_build(p_calc_clusters)
cluster_data <- built_clusters$data[[3]] 
cluster_data$x_date <- as.Date(cluster_data$x, origin = "1970-01-01")

text_clusters <- cluster_data %>%
  filter(x_date == min_date) %>%
  select(x_date, y, label) %>%
  rename(x = x_date)

# 10. Assemble final plot
cat("Assembling final plot...\n")
p_final <- p_base + 
  geom_text(
    data = text_clusters, 
    aes(x = x, y = y, label = label), 
    inherit.aes = FALSE,       
    size = 3, 
    fontface = "bold"
  ) +
  geom_text(
    data = text_stocks, 
    aes(x = x, y = y, label = stock_name), 
    inherit.aes = FALSE,       
    size = 0.8,                
    color = "gray20",          
    alpha = 0.7,               
    hjust = 0.5,               
    vjust = 0.5                
  )

# 11. Save to PDF and PNG
output_pdf <- file.path(out_dir, paste0("alluvial_", event_name, "_ggalluvial.pdf"))
output_png <- file.path(out_dir, paste0("alluvial_", event_name, "_ggalluvial.png"))

cat("Saving plot to", output_pdf, "and", output_png, "...\n")

# Add limitsize = FALSE to allow wide timelines (e.g., COVID, Dot-Com) 
# which intentionally exceed the default 50-inch safety limit
ggsave(output_pdf, plot = p_final, width = plot_width_inches, height = 9, device = "pdf", limitsize = FALSE)
ggsave(output_png, plot = p_final, width = plot_width_inches, height = 9, dpi = 300, device = "png", limitsize = FALSE)

cat("✓ Done!\n")