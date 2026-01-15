#--------------------------------------------------------------------------------------------------------#
#                     Time-series forecasting framework for export price prediction                      #
#                                                                                                        #
#      Rolling-origin expanding-window evaluation with one-step-ahead forecasting (out-of-sample)        #
#                                                                                                        #
#      Models implemented:                                                                               #
#          • ARIMA                                                                                       #
#          • ARIMAX with exogenous variables                                                             #
#          • Feed-forward neural networks                                                                #
#                                                                                                        #
#      Current workflow:                                                                                 #
#          • Best model specifications fixed from previous model selection                               #
#          • Prediction functions for ARIMA, ARIMAX and FF under rolling-origin setup                    #
#          • Training-only standardization and proper back-transformation of predictions                 #
#          • Generation of point forecasts and 95% prediction intervals                                  #
#          • Use of feature subsets chosen in earlier model comparison                                   #
#                                                                                                        #
#      Note: Most methodological hyperparameters are now fixed; analysis focuses on forecasting results  #
#            and behavior of selected features rather than sensitivity to design choices.                #
#                                                                                                        #
#      author: Matheus Lourenço 04/2025 ; modified 01/2026                                               #
#--------------------------------------------------------------------------------------------------------#

#cleaning workspace..
rm(list=ls())

#defining workspace..
dir= "C:/Matheus/Universidade/Doutorado/Vinicius"
setwd(dir)
run_models=FALSE #set TRUE if you want to run all models (tuning phase) again..

#packages... ------------------------------------------------------------------------------------------------------------
#Python must be installed. version:3.10 is compatible with Keras: https://www.python.org/downloads/release/python-3100/
#Click in "Windows installer (64-bit)" and select "add Python 3.10 to PATH" to be used in any terminal
#Install Anaconda: https://www.anaconda.com/download/
#Install Rtools(34): https://cran.r-project.org/bin/windows/Rtools/
#installing Keras steps..
#install.packages("keras") 
#library(keras)
#install_keras(method = "virtualenv", python_version = "3.10") #now you can install KERAS API in R
#testing 
library(keras)
to_categorical(0:3) #testing keras 
#packages for parallel processing---
#install.packages("foreach")
#install.packages("doParallel")
#install.packages("tensorflow")
#install.packages("ggplot2")
library(gridExtra)
library(tensorflow)
library(keras)
library(foreach)
library(doParallel)
library(ggplot2)
library(scales)
library(GGally)
library(tidyr)
library(dplyr)
library(combinat)
library(corrplot)
library(forecast)
library(patchwork)
#-----------------------------------------------------------------------------------------------------------------------


#reading csv data file
prices<- read.csv("precos_camaroes_completo.csv",sep=",",dec=".")

#creating the year and month variables
split_year_month <- strsplit(prices$YearMonth, "-")
prices$year <- sapply(split_year_month, `[`, 1)
prices$month <- sapply(split_year_month, `[`, 2)
prices$index<- seq(1:length(prices$year))

# convert YearMonth to date
prices$YearMonth <- as.Date(paste0(prices$YearMonth, "-01"))
# Detect where Aquaculture_Export_Dol is NA
na_ranges <- prices %>%
  mutate(is_na = is.na(Aquaculture_Export_Dol),
         time_id = row_number()) %>%
  mutate(group = cumsum(is_na != lag(is_na, default = FALSE))) %>%
  group_by(group) %>%
  filter(is_na) %>%
  summarise(
    start = min(YearMonth),
    end = max(YearMonth),
    n_months = n()
  ) %>%
  filter(n_months >= 1)  # taking 1 month or more


#exploratory analysis -----
# First long format 
prices_long <- prices %>%
 tidyr::pivot_longer(cols = c(
    Aquaculture_Export_Dol,
    Aquaculture_whlsl_Dol,
    Capture_Export_Dol,
    Exchange_Rate
  ),
  names_to = "series", values_to = "value") %>%
  mutate(series = dplyr::recode(series,
                                "Aquaculture_Export_Dol" = "AED",  # Export farmed shrimp
                                "Aquaculture_whlsl_Dol" = "AWD",  # Wholesale farmed shrimp
                                "Capture_Export_Dol"    = "WED",  # Export wild shrimp
                                "Exchange_Rate"         = "ER"))  # USD/BRL exchange rate

#Time series plot...
p1 <- ggplot(prices_long, aes(x = YearMonth, y = value, color = series)) +
  geom_rect(data = na_ranges,
            aes(xmin = start, xmax = end, ymin = -Inf, ymax = Inf),
            inherit.aes = FALSE, fill = "gray90", alpha = 0.9) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 1.5) +
  scale_x_date(
    breaks = seq.Date(as.Date("2013-01-01"), as.Date("2025-09-01"), by = "6 months"),
    limits = as.Date(c("2013-01-01", "2025-09-01")),
    labels = date_format("%b\n%Y"),
    expand = c(0,0)) +
  labs(x = "Date", y = "Price (USD/kg)", color = "") +
  theme_classic(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    strip.background = element_blank(),
    plot.margin = unit(rep(0.05, 4), "cm"),
    legend.position = "bottom",
    legend.box.spacing = unit(0, "pt"))

p1
#saving as png file
ggplot2::ggsave("Price_Series.png",plot=p1, device = "png", units = "cm",
                                      width = 29, height = 18)

#Correlation graphs using GGally
 selected <- prices %>%
   select(Aquaculture_Export_Dol, Aquaculture_whlsl_Dol,
          Capture_Export_Dol, Exchange_Rate) %>%
   rename(
     AED = Aquaculture_Export_Dol,   # Export farmed shrimp
     AWD = Aquaculture_whlsl_Dol,    # Wholesale farmed shrimp
     WED = Capture_Export_Dol,       # Export wild shrimp
     ER  = Exchange_Rate             # USD/BRL exchange rate
   )


#Cross-Correlation graphics
 custom_cor <- function(data, mapping, ...) {
   ggplot(data = data, mapping = mapping) +
     geom_point(alpha = 0.5, color = "gray40") +
   geom_smooth(method = "loess", se = FALSE, color = "blue", ...) +
     geom_smooth(method = "lm", se = FALSE, color = "red", linetype = "dashed", ...)
 }
 p2 <- GGally::ggpairs(selected,
                       upper = list(continuous = wrap("cor", size = 4)),
                       lower = list(continuous = custom_cor),
                       diag = list(continuous = wrap("barDiag", fill = "gray80"))) +
   theme_classic(base_size = 14)
 p2

 ggplot2::ggsave("Correlation_Series.png",plot=p2, device = "png", units = "cm",
                 width = 30, height = 23)



#===========================================================================
#                       --- Tuning phase ---                                 
# FF, LSTM, ARIMA, ARIMAX models
# Rolling-origin/ expanding-window comparison
# train and test progressively, no future data leakage
# Train nt-1 and test nt/ test horizon= 1
#===========================================================================

if (run_models == TRUE) {
  
  # -------------------------------
  # Libraries
  # -------------------------------
  library(dplyr)
  library(keras)
  library(tensorflow)
  library(forecast)
  library(doParallel)
  library(foreach)
  
  # -------------------------------
  # Data preparation
  # -------------------------------
  prices_sub <- prices %>% filter(!is.na(Aquaculture_Export_Dol))
  
  df <- data.frame(
    y  = prices_sub$Aquaculture_Export_Dol,
    x1 = prices_sub$Aquaculture_whlsl_Dol,
    x2 = prices_sub$Capture_Export_Dol,
    x3 = prices_sub$Exchange_Rate
  )
  
  y_all <- df$y
  x_all <- df[, c("x1","x2","x3")]
  
  # -------------------------------
  # Feature combinations
  # -------------------------------
  features <- colnames(x_all)
  feature_combinations <- unlist(
    lapply(seq_along(features), function(k)
      combn(features, k, simplify = FALSE)),
    recursive = FALSE
  )
  
  # -------------------------------
  # Expanding-window configuration
  # -------------------------------
  
  expanding_splits <- function(n, window_size, h, n_folds) {
    
    splits <- vector("list", n_folds)
    
    for (i in seq_len(n_folds)) {
      
      train_start <- 1
      train_end   <- window_size + (i - 1) * h
      
      test_start  <- train_end + 1
      test_end    <- train_end + h
      
      if (test_end > n) break
      
      splits[[i]] <- list(
        train = train_start:train_end,
        test  = test_start:test_end
      )
    }
    
    splits
  }
  
  n <- length(y_all)
  
  window_size <- 5   # initial window size
  h <- 1                 # prediction horizon
  n_folds <- 80       #number of folds to split the time series 
  
  splits <- expanding_splits(
    n = n,
    window_size = window_size,
    h = h,
    n_folds = n_folds
  )
  
  n_splits_eff= length(splits)
  
  
  
  # -------------------------------
  # Sliding window (LSTM)
  # -------------------------------
  sliding_window_h <- function(x, y, look_back, h) {
    
    n <- nrow(x)
    n_samples <- n - look_back - h + 1
    if (n_samples <= 0) return(NULL)
    
    X <- array(NA, dim = c(n_samples, look_back, ncol(x)))
    Y <- matrix(NA, nrow = n_samples, ncol = h)
    
    for (i in seq_len(n_samples)) {
      X[i,,] <- x[i:(i + look_back - 1), ]
      Y[i, ] <- y[(i + look_back):(i + look_back + h - 1)]
    }
    
    list(x = X, y = Y)
  }
  
  # -------------------------------
  # Metrics
  # -------------------------------
  metrics_fun <- function(y, yhat, y_train) {
    mae  <- mean(abs(y - yhat))
    rmse <- sqrt(mean((y - yhat)^2))
    mase <- mae / mean(abs(diff(y_train)))
    c(mae = mae, rmse = rmse, mase = mase)
  }
  
  mode_int <- function(x) {
    ux <- na.omit(x)
    if (length(ux) == 0) return(NA_integer_)
    as.integer(names(which.max(table(ux))))
  }
  
  # ---------------------------------------
  # Hyperparameters- Classical formualation
  # ---------------------------------------
  hyper_grid <- expand.grid(
    model     = c("FF","LSTM"),
    look_back = c(2),        #
    units     = c(32),       # 
    dropout   = c(0.1),      # 
    batch     = c(16),       # 
    epochs    = c(100),      # 
    optimizer = "adam",
    stringsAsFactors = FALSE
  )
  hyper_grid$look_back[hyper_grid$model == "FF"] <- 0
  
  #control options (Keras memmory usage)
  Sys.setenv(TF_CPP_MIN_LOG_LEVEL = "3")
  options(keras.progress_bar = FALSE)
  
  #===========================================================================
  # OUTER LOOP — FEATURES (SEQUENTIAL)
  # BATCH RUNNING- EACH FEATURE COMBINATION IS SAVE AS A BATCH AT THE END
  #===========================================================================
  
  for (f in feature_combinations) {
    
    message("===================================================")
    message("Running feature set: ", paste(f, collapse = ", "))
    message("===================================================")
    
    x_feat <- x_all[, f, drop = FALSE]
    
    # -------------------------------
    # CLUSTER 
    # -------------------------------
    cl <- makeCluster(max(detectCores() - 1, 1))
    registerDoParallel(cl)
    
    # ------------------------------------------------
    # PARALLEL PROCESSING: ARIMA / ARIMAX / FF / LSTM
    # ------------------------------------------------
    results_list <- foreach(
      hp = seq_len(nrow(hyper_grid)),
      .combine = rbind,
      .packages = c("forecast","dplyr","keras")
    ) %dopar% {
      
      param <- hyper_grid[hp, ]
      fold_res <- vector("list", length(splits))
      
      for (fold in seq_along(splits)) {
        
        rows <- list()   
        
        tr <- splits[[fold]]$train
        ts <- splits[[fold]]$test
        
        y_tr_raw <- y_all[tr]
        y_ts_raw <- y_all[ts]
        x_tr_raw <- x_feat[tr,,drop=FALSE]
        x_ts_raw <- x_feat[ts,,drop=FALSE]
        
        # scaling
        y_mean <- mean(y_tr_raw); y_sd <- sd(y_tr_raw)
        x_mean <- apply(x_tr_raw,2,mean); x_sd <- apply(x_tr_raw,2,sd)
        
        y_tr <- (y_tr_raw - y_mean)/y_sd
        y_ts <- (y_ts_raw - y_mean)/y_sd
        x_tr <- scale(x_tr_raw, x_mean, x_sd)
        x_ts <- scale(x_ts_raw, x_mean, x_sd)
        
        # --------------------------------------------------
        # ARIMA / ARIMAX — IT RUNS JUST ONCE  (hp == 1)
        # --------------------------------------------------
        if (hp == 1) {
          
          fit_a <- auto.arima(y_tr, seasonal = FALSE)
          order_a <- arimaorder(fit_a)
          fc_a <- forecast(fit_a, h = h)$mean
          m_a <- metrics_fun(y_ts, fc_a, y_tr)
          
          fit_ax <- auto.arima(y_tr, xreg = x_tr, seasonal = FALSE)
          order_ax <- arimaorder(fit_ax)
          fc_ax <- forecast(fit_ax, xreg = x_ts, h = h)$mean
          m_ax <- metrics_fun(y_ts, fc_ax, y_tr)
          
          rows <- c(rows, list(
            data.frame(
              model = "ARIMA",
              look_back = NA, units = NA, dropout = NA,
              batch = NA, epochs = NA, optimizer = NA,
              p = order_a["p"], d = order_a["d"], q = order_a["q"],
              t(m_a)
            )
          ))
          
          rows <- c(rows, list(
            data.frame(
              model = "ARIMAX",
              look_back = NA, units = NA, dropout = NA,
              batch = NA, epochs = NA, optimizer = NA,
              p = order_ax["p"], d = order_ax["d"], q = order_ax["q"],
              t(m_ax)
            )
          ))
        }
        
        # --------------------------------------------------
        # FF or LSTM models (neural networks)
        # --------------------------------------------------
        if (param$model == "FF") {
          
          model <- keras_model_sequential() %>%
            layer_dense(param$units, activation="relu",
                        input_shape=ncol(x_tr)) %>%
            layer_dropout(param$dropout) %>%
            layer_dense(1)
          
          model %>% compile(optimizer=param$optimizer, loss="mse")
          model %>% fit(x_tr, y_tr,
                        epochs=param$epochs,
                        batch_size=param$batch,
                        verbose=0)
          
          pred_nn <- as.numeric(model %>% predict(x_ts))
          m_nn <- metrics_fun(y_ts, pred_nn, y_tr)
          
        } else {
          
          sw_tr <- sliding_window_h(x_tr, y_tr,
                                    param$look_back, h)
          if (is.null(sw_tr)) {
            fold_res[[fold]] <- NULL
            next
          }
          
          model <- keras_model_sequential() %>%
            layer_lstm(param$units,
                       input_shape=c(param$look_back, ncol(x_tr))) %>%
            layer_dropout(param$dropout) %>%
            layer_dense(h)
          
          model %>% compile(optimizer=param$optimizer, loss="mse")
          model %>% fit(sw_tr$x, sw_tr$y,
                        epochs=param$epochs,
                        batch_size=param$batch,
                        verbose=0)
          
          last_window <- array(
            x_tr[(nrow(x_tr)-param$look_back+1):nrow(x_tr),],
            dim=c(1, param$look_back, ncol(x_tr))
          )
          
          pred_nn <- as.numeric(model %>% predict(last_window))
          m_nn <- metrics_fun(y_ts, pred_nn, y_tr)
        }
        
        rows <- c(rows, list(
          data.frame(
            model = param$model,
            look_back = param$look_back,
            units = param$units,
            dropout = param$dropout,
            batch = param$batch,
            epochs = param$epochs,
            optimizer = param$optimizer,
            p = NA, d = NA, q = NA,
            t(m_nn)
          )
        ))
        
        fold_res[[fold]] <- bind_rows(rows)
        
        if (exists("model")) { rm(model); k_clear_session(); gc() }
      }
      
      bind_rows(fold_res) %>%
        group_by(
          model,
          look_back, units, dropout,
          batch, epochs, optimizer
        ) %>%
        summarise(
          mae  = mean(mae),
          rmse = mean(rmse),
          mase = mean(mase),
          
          p = mode_int(p),
          d = mode_int(d),
          q = mode_int(q),
          
          .groups = "drop"
        ) %>%
        mutate(
          features = paste(f, collapse = ","),
          h = h,
          n_splits = n_splits_eff
        )
    }
    
    stopCluster(cl)
    registerDoSEQ()
    if (exists("model")) {rm(model);k_clear_session();gc()}
    
    
    # --------------------------------------------------------
    # SAVE BATCH- Running by batch (each feature combination)
    # --------------------------------------------------------
    fname <- paste0(
      "rolling_origin_all_models_h", h,
      "_splits", n_splits_eff,
      "_features_", paste(f, collapse="_"),
      ".csv")
    
    write.csv(results_list,fname, row.names=FALSE)
    
    gc()
  }

  
# list result files
dir_path <- getwd()
files <- list.files(
  path = dir_path,
  pattern = "^rolling_origin_all_models_h.*\\.csv$",
  full.names = TRUE
)
  
# lread and bind
final_results <- files %>%
  lapply(read.csv, stringsAsFactors = FALSE) %>%
  bind_rows()
  
# write final results data frame
write.csv(
  final_results,
  file = "rolling_origin_all_models_final2.csv",
  row.names = FALSE
 )
}
#=============================================================================================#
#                               end of modelling phase                                        #
#=============================================================================================#


 # PATH where the csv's were saved
 dir_path <- getwd()
 
 #read "rolling_origin_all_models_final2.csv" file if you don't want to run the foreach loop testing several models
 if (!exists("final_results")) {
   final_results <- read.csv("rolling_origin_all_models_final2.csv", sep = ",", dec = ".")
 }
 
 
#libraries....
library(gridExtra)
library(tensorflow)
library(keras)
library(foreach)
library(doParallel)
library(ggplot2)
library(scales)
library(GGally)
library(tidyr)
library(dplyr)
library(combinat)
library(corrplot)
library(randomForest)
library(DALEX)
library(forecast)

#=====================================
#Exploratory analysis and best model
#==================================== 
 #best architectures (mean MAE,RMSE and R2)
 final_results %>%
   group_by(model) %>%
   summarise(
     mean_mae = mean(mae, na.rm = TRUE),
     sd_mae   = sd(mae, na.rm = TRUE),
     mean_mase = mean(rmse, na.rm = TRUE),
     sd_mase   = sd(rmse, na.rm = TRUE),
     n = n()
   )

 #best MAE, best 5 models
 top_models <- final_results %>%
   group_by(model) %>%
   arrange(mae, .by_group = TRUE) %>%
   slice(1) %>%
   ungroup() %>%
   arrange(mae)
 
 print(top_models) 
 #write top models
 write.csv(top_models, "top_models_final_results.csv", row.names = FALSE)
 


#=====================================
#Exploratory analysis and best model
#====================================
library(tidyr)
library(dplyr)
library(ggplot2)
library(randomForest)
library(DALEX)


# Models vs MAE
 p3 <- final_results %>%
   mutate(model = factor(
     model,
     levels = c("ARIMA", "ARIMAX", "FF", "LSTM")
   )) %>%
   ggplot(aes(x = model, y = mae)) +
   geom_boxplot(
     fill = "gray85",
     color = "black",
     width = 0.6,
     outlier.shape = 16,
     outlier.size = 1.5
   ) +
   # geom_jitter(
   #   width = 0.15,
   #   alpha = 0.25,
   #   size = 1.5
   
   labs(
     x = "",
     y = "Mean Absolute Error (MAE)"
   ) +
   theme_classic(base_size = 14)
 
 p3
ggplot2::ggsave("MAE_model_type.png",plot=p3, device = "png", units = "cm",
                width = 14, height = 12)


                            #=================================================#
                            #      Defining the best model (Lowest MAE)       #
                            #=================================================#


#diretorio de onde esta o csv dos preços e dos resultados finais
# diretório onde estão os csvs
getwd()
# ou, se quiser fixar:

#read "rolling_origin_all_models_final2.csv" file if you don't want to run the foreach loop testing several models
if (!exists("final_results")) {
  final_results <- read.csv("rolling_origin_all_models_final2.csv", sep = ",", dec = ".")
}

#reading csv data file
prices<- read.csv("precos_camaroes_completo.csv",sep=",",dec=".")

#creating the year and month variables
split_year_month <- strsplit(prices$YearMonth, "-")
prices$year <- sapply(split_year_month, `[`, 1)
prices$month <- sapply(split_year_month, `[`, 2)
prices$index<- seq(1:length(prices$year))

# convert YearMonth to date
prices$YearMonth <- as.Date(paste0(prices$YearMonth, "-01"))
# Detect where Aquaculture_Export_Dol is NA
na_ranges <- prices %>%
  mutate(is_na = is.na(Aquaculture_Export_Dol),
         time_id = row_number()) %>%
  mutate(group = cumsum(is_na != lag(is_na, default = FALSE))) %>%
  group_by(group) %>%
  filter(is_na) %>%
  summarise(
    start = min(YearMonth),
    end = max(YearMonth),
    n_months = n()
  ) %>%
  filter(n_months >= 1)  # taking 1 month or more


#----------------------------------------------------------------------------------
#defining the best model (Lowest MAE) per category (Neural nets and Arima models)
#----------------------------------------------------------------------------------
top_models <- final_results %>%
  group_by(model) %>%
  arrange(mae, .by_group = TRUE) %>%
  slice(1) %>%
  ungroup() %>%
  arrange(mae)

best_lstm<-top_models[top_models$model=="LSTM",]
best_ff<-top_models[top_models$model=="FF",]
best_arima<-top_models[top_models$model=="ARIMA",]
best_arimax<- top_models[top_models$model=="ARIMAX",]


#============================================================
#  FEATURE MAP (LSTM FEATURES → PRICES NAMES)
#============================================================
feature_map <- c(
  x1 = "Aquaculture_whlsl_Dol",
  x2 = "Capture_Export_Dol",
  x3 = "Exchange_Rate"
)


#============================================================
#  LIBRARIES
#============================================================
library(tidyverse)
library(keras)
library(tensorflow)

#------------------------------------------------------------
# SLIDING WINDOW CONSTRUCTION (h = 1)
#
# This function converts time–series data into supervised-learning
# sequences for LSTM models. A rolling window of length 'look_back'
# is used to predict the next value (forecast horizon h = 1).
#
# Principle:
# - The LSTM learns a nonlinear function between past observations 
#   of the predictors X(t-look_back,...,t-1) and the target y(t).
#
# Assumptions:
# - local stationarity over each window
# - temporal ordering is respected (no information leakage from the future)
# - horizon = 1, but the window is reused recursively for multi-step forecasting
#
# Output:
# - 3D tensor X for LSTM input (samples × look_back × n_features)
# - vector Y containing the next time step values.
#------------------------------------------------------------

sliding_window_h1 <- function(x, y, look_back) {
    n <- nrow(x)
    n_samples <- n - look_back
    if (n_samples <= 0) return(NULL)
    
    X <- array(NA, dim = c(n_samples, look_back, ncol(x)))
    Y <- numeric(n_samples)
    
    for (i in seq_len(n_samples)) {
      X[i,,] <- x[i:(i + look_back - 1), ]
      Y[i] <- y[i + look_back]
    }
    
    list(x = X, y = Y)
  }

#------------------------------------------------------------
# IDENTIFICATION OF MISSING-DATA BLOCKS
#
# This routine detects *contiguous blocks* of missing observations
# in the target series. Missing values are not treated individually,
# but as temporal gaps, which are later forecasted recursively.
#
# Principle:
# - gaps are filled using model-based forecasts instead of interpolation.
#
# Assumptions:
# - missingness is not informative about the level of the variable
#   (i.e., MAR / non-adversarial missingness)
#------------------------------------------------------------

get_na_blocks <- function(y) {
    rle_na <- rle(is.na(y))
    ends <- cumsum(rle_na$lengths)
    starts <- ends - rle_na$lengths + 1
    
    tibble(
      is_na = rle_na$values,
      start = starts,
      end = ends
    ) |> filter(is_na)
  }

#------------------------------------------------------------
# RECURSIVE LSTM-X FORECASTING (h = 1, REAL EXOGENOUS X)
#
# This function imputes missing blocks in the target series using
# a multivariate LSTM model with *observed exogenous predictors* (LSTM-X).
#
# How it works conceptually:
# 1) An LSTM is trained using all past observed data up to the start
#    of each missing block.
# 2) Forecasts are generated sequentially inside the gap.
# 3) The prediction uses:
#       - past values of X from the block (observed and real)
#       - past Y only from observed history (no self-feeding of predicted Y)
#
# Principles:
# - recursive 1-step-ahead forecasting
# - exogenous drivers are assumed known during the missing period
#
# Assumptions:
# - exogenous features are correctly measured and available
# - the relation learned prior to the gap remains valid during the gap
# - repeated refitting (n_rep) stabilizes stochastic NN training
#
# Uncertainty:
# - prediction intervals are empirical, based on repetitions (Monte Carlo).
#------------------------------------------------------------

lstm_recursive_x <- function(
    x_tr, y_tr, x_future,
    best_lstm,
    n_rep
) {
  
  look_back <- best_lstm$look_back
  h <- nrow(x_future)
  
  sw <- sliding_window_h1(
    x_tr, y_tr,
    look_back = look_back
  )
  
  if (is.null(sw)) {
    stop("Recursive LSTM-X: cannot form initial window")
  }
  
  preds_rep <- matrix(NA, n_rep, h)
  
  for (k in 1:n_rep) {
    
    model <- keras_model_sequential() %>%
      layer_lstm(
        units = best_lstm$units,
        input_shape = c(look_back, ncol(x_tr))
      ) %>%
      layer_dropout(best_lstm$dropout) %>%
      layer_dense(1)
    
    model %>% compile(
      optimizer = best_lstm$optimizer,
      loss = "mse"
    )
    
    model %>% fit(
      sw$x, sw$y,
      epochs = best_lstm$epochs,
      batch_size = best_lstm$batch,
      verbose = 0
    )
    
    last_x <- x_tr[(nrow(x_tr) - look_back + 1):nrow(x_tr), , drop = FALSE]
    
    for (j in 1:h) {
      
      x_input <- array(
        last_x,
        dim = c(1, look_back, ncol(x_tr))
      )
      
      pred <- as.numeric(model %>% predict(x_input))
      preds_rep[k, j] <- pred
      
      last_x <- rbind(
        last_x[-1, , drop = FALSE],
        x_future[j, , drop = FALSE]
      )
    }
  }
  
  list(
    mean = colMeans(preds_rep),
    lw   = apply(preds_rep, 2, quantile, 0.025),
    up   = apply(preds_rep, 2, quantile, 0.975)
  )
}

#------------------------------------------------------------
# MAIN LOOP OVER MISSING BLOCKS
#
# For each detected NA block:
# - the model is trained only on data preceding the block
# - the series used for training is complete (NAs removed)
# - scaling parameters (mean/sd) are computed from the training set only
#   to avoid information leakage.
#
# Key methodological choices:
# - purely historical information is used
# - recursive forecasting inside each missing block
#
# Principle:
# - this mimics a real-time analyst who must forecast without knowing
#   future values of the target variable.
#------------------------------------------------------------

na_blocks <- get_na_blocks(prices$Aquaculture_Export_Dol)
lstm_preds <- list()
n_rep <- 10

for (b in seq_len(nrow(na_blocks))) {
  
  train_end <- na_blocks$start[b] - 1
  
  df_tr <- prices[1:train_end, ] |> drop_na(Aquaculture_Export_Dol)
  
  #RESPONSE
  
  y_tr_raw <- df_tr$Aquaculture_Export_Dol
  
#  FEATURES DO MELHOR LSTM
  
  lstm_feats <- strsplit(best_lstm$features, ",")[[1]]
  lstm_feats_prices <- feature_map[lstm_feats]
  
  x_tr_raw <- df_tr |> select(all_of(lstm_feats_prices))
  
#  SCALING
  
  y_mean <- mean(y_tr_raw); y_sd <- sd(y_tr_raw)
  x_mean <- apply(x_tr_raw, 2, mean)
  x_sd <- apply(x_tr_raw, 2, sd)
  
  y_tr <- (y_tr_raw - y_mean) / y_sd
  x_tr <- scale(x_tr_raw, x_mean, x_sd)
  
#  X FUTURE REAL (without NA)
  
  x_future_raw <- prices[
    na_blocks$start[b]:na_blocks$end[b],
    lstm_feats_prices,
    drop = FALSE
  ]
  
  x_future <- scale(x_future_raw, x_mean, x_sd)
  
  rec <- lstm_recursive_x(
    x_tr = x_tr,
    y_tr = y_tr,
    x_future = x_future,
    best_lstm = best_lstm,
    n_rep = n_rep
  )
  
  lstm_preds[[b]] <- tibble(
    index = na_blocks$start[b]:na_blocks$end[b],
    pred = rec$mean * y_sd + y_mean,
    lw = rec$lw * y_sd + y_mean,
    up = rec$up * y_sd + y_mean,
    model = "LSTM"
  )
}

lstm_na_pred <- bind_rows(lstm_preds)

#============================================================
#  END
#============================================================



#--------------------------------------------------------------
# ROLLING-ORIGIN FORECAST FOR THE COMPLETE SERIES
#
# This function performs expanding-window, rolling-origin forecasting
# over the entire time series whenever the true value is available.
#
# Principle:
# - at each time t, only data up to t-1 are used to train the model
# - this avoids look-ahead bias and simulates operational forecasting
#
# Assumptions:
# - data-generating process is locally stable across the window
# - model does not use future information at any point
#
# Uncertainty:
# - forecast distribution derived from repeated refitting (n_rep)
#---------------------------------------------------------------
lstm_rolling_predict <- function(
    prices,
    best_lstm,
    feature_map,
    n_rep = 10
) {
  
  lstm_feats <- strsplit(best_lstm$features, ",")[[1]]
  lstm_feats_prices <- feature_map[lstm_feats]
  
  y <- prices$Aquaculture_Export_Dol
  X <- prices[, lstm_feats_prices, drop = FALSE]
  
  T <- nrow(prices)
  look_back <- best_lstm$look_back
  
  preds_mean <- rep(NA_real_, T)
  preds_lw   <- rep(NA_real_, T)
  preds_up   <- rep(NA_real_, T)
  
  for (t in seq(look_back + 1, T)) {
    
    if (is.na(y[t])) next
    
    df_tr <- prices[1:(t - 1), ] |> drop_na(Aquaculture_Export_Dol)
    if (nrow(df_tr) <= look_back) next
    
    y_tr_raw <- df_tr$Aquaculture_Export_Dol
    x_tr_raw <- df_tr[, lstm_feats_prices, drop = FALSE]
    
    y_mean <- mean(y_tr_raw)
    y_sd   <- sd(y_tr_raw)
    x_mean <- apply(x_tr_raw, 2, mean)
    x_sd   <- apply(x_tr_raw, 2, sd)
    
    y_tr <- (y_tr_raw - y_mean) / y_sd
    x_tr <- scale(x_tr_raw, x_mean, x_sd)
    
    sw <- sliding_window_h1(x_tr, y_tr, look_back)
    if (is.null(sw)) next
    
    preds_rep <- numeric(n_rep)
    
    for (k in seq_len(n_rep)) {
      
      model <- keras_model_sequential() %>%
        layer_lstm(
          units = best_lstm$units,
          input_shape = c(look_back, ncol(x_tr))
        ) %>%
        layer_dropout(best_lstm$dropout) %>%
        layer_dense(1)
      
      model %>% compile(
        optimizer = best_lstm$optimizer,
        loss = "mse"
      )
      
      model %>% fit(
        sw$x, sw$y,
        epochs = best_lstm$epochs,
        batch_size = best_lstm$batch,
        verbose = 0
      )
      
      last_x <- array(
        x_tr[(nrow(x_tr) - look_back + 1):nrow(x_tr), ],
        dim = c(1, look_back, ncol(x_tr))
      )
      
      preds_rep[k] <- as.numeric(model %>% predict(last_x))
      k_clear_session()
      rm(model)
      gc()
    }
    
    preds_mean[t] <- mean(preds_rep) * y_sd + y_mean
    preds_lw[t]   <- quantile(preds_rep, 0.025) * y_sd + y_mean
    preds_up[t]   <- quantile(preds_rep, 0.975) * y_sd + y_mean
  }
  
  tibble(
    index = seq_len(T),
    pred  = preds_mean,
    lw    = preds_lw,
    up    = preds_up,
    model = "LSTM"
  )
}


lstm_full_series_pred <- lstm_rolling_predict(
  prices = prices,
  best_lstm = best_lstm,
  feature_map = feature_map,
  n_rep = 3
)


#final data frame
lstm_pred <- lstm_full_series_pred %>%
  left_join(lstm_na_pred, by = "index") %>%
  mutate(
    pred = coalesce(pred.x, pred.y),
    lw   = coalesce(lw.x, lw.y),
    up   = coalesce(up.x, up.y),
    model = coalesce(model.x, model.y)
  ) %>%
  select(index, pred, lw, up, model)


#============================================================
# FEED-FORWARD NEURAL NETWORK: ROLLING-ORIGIN FORECASTING
#
# This function produces out-of-sample forecasts using a
# fully-connected feed-forward neural network (FFNN).
#
# Forecasting design:
# - expanding window (rolling origin) evaluation
# - at each time t the model is re-estimated using data up to t−1
# - the model never has access to future information (no look-ahead bias)
#
# Treatment of missing data:
# - only observations where y is available are used for training
# - predictions can still be generated even when y_t is missing,
#   provided X_t is observed
#
# Uncertainty quantification:
# - FFNN training is stochastic due to random initialization
# - the model is refit n_rep times
# - prediction intervals are empirical, based on the distribution of
#   repeated network predictions (Monte Carlo approach)
#============================================================
ff_rolling_predict <- function(
    df,
    best_ff,
    n_rep = 10,
    min_n = 5   # minimum set
){
  
  y <- df$Aquaculture_Export_Dol
  ff_feats <- strsplit(best_ff$features, ",")[[1]]
  ff_feats_prices <- feature_map[ff_feats]
  X <- df[, ff_feats_prices, drop = FALSE]
  
  T <- nrow(df)
  
  pred_mean <- rep(NA_real_, T)
  pred_lw   <- rep(NA_real_, T)
  pred_up   <- rep(NA_real_, T)
  
  for(t in 2:T){
    
    ## X_t observed
    if(any(is.na(df[t, ff_feats_prices]))) next
    
    ## training set until t-1
    df_tr <- df[1:(t-1), ]
    
    ## we need observed y to train
    df_tr <- df_tr |> tidyr::drop_na(Aquaculture_Export_Dol)
    
    ## viability check to train
    if(nrow(df_tr) < min_n) next
    
    y_tr_raw <- df_tr$Aquaculture_Export_Dol
    X_tr_raw <- df_tr[, ff_feats_prices, drop = FALSE]
    
    ## scaling
    y_mean <- mean(y_tr_raw)
    y_sd   <- sd(y_tr_raw)
    
    x_mean <- apply(X_tr_raw, 2, mean)
    x_sd   <- apply(X_tr_raw, 2, sd)
    
    y_tr <- (y_tr_raw - y_mean) / y_sd
    X_tr <- scale(X_tr_raw, center = x_mean, scale = x_sd)
    
    preds_rep <- numeric(n_rep)
    
    for(k in seq_len(n_rep)){
      
      model <- keras_model_sequential() %>%
        layer_dense(units = best_ff$units,
                    input_shape = ncol(X_tr)) %>%
        layer_dense(units = best_ff$units) %>%
        layer_dense(units = 1)
      
      model %>% compile(
        optimizer = best_ff$optimizer,
        loss = "mse"
      )
      
      model %>% fit(
        X_tr,
        y_tr,
        epochs = best_ff$epochs,
        batch_size = best_ff$batch,
        verbose = 0
      )
      
      ## Using x_t even y_t is NA
      x_new <- scale(
        df[t, ff_feats_prices, drop = FALSE],
        center = x_mean,
        scale = x_sd
      )
      
      preds_rep[k] <- as.numeric(model %>% predict(as.matrix(x_new)))
      k_clear_session()
      rm(model)
      gc()
    }
    
    pred_mean[t] <- mean(preds_rep) * y_sd + y_mean
    pred_lw[t]   <- quantile(preds_rep, 0.025) * y_sd + y_mean
    pred_up[t]   <- quantile(preds_rep, 0.975) * y_sd + y_mean
  }
  
  tibble::tibble(
    index = seq_len(T),
    pred = pred_mean,
    lw = pred_lw,
    up = pred_up,
    model = "FF"
  )
}


ff_pred <- ff_rolling_predict(
    prices,
    best_ff,
    n_rep = 5,
    min_n = 5 
)


#============================================================
# ARIMA MODEL: ROLLING-ORIGIN ONE-STEP-AHEAD FORECASTING
#
# This function generates out-of-sample ARIMA forecasts using an
# expanding-window (rolling origin) evaluation scheme.
#
# Conceptual principle:
# - ARIMA models capture temporal dependence in the target series
#   through autoregressive terms (AR), differencing (I), and moving
#   average terms (MA).
# - The model assumes that all relevant information for forecasting y_t
#   is contained in the past history of y (univariate setting).
#
# Forecasting design:
# - at each time t, the ARIMA model is re-estimated using data up to t−1
# - only past information is used, so no look-ahead bias is introduced
# - forecasts are strictly one-step-ahead (h = 1)
#============================================================
library(forecast)

arima_rolling_predict <- function(
    y,
    order = c(p, d, q),
    seasonal = c(0,0,0),
    min_n = 5
){
  T <- length(y)
  
  pred <- rep(NA_real_, T)
  lw   <- rep(NA_real_, T)
  up   <- rep(NA_real_, T)
  
  for(t in 2:T){
    
    # data until t-1
    y_tr_raw <- y[1:(t-1)]
    
    # remove NA
    y_tr <- y_tr_raw[!is.na(y_tr_raw)]
    
    if(length(y_tr) < min_n) next
    
    ## -------- scaling (only training) --------
    mu <- mean(y_tr)
    sd <- sd(y_tr)
    
    # protection for sd = 0
    if(sd == 0) next
    
    y_tr_sc <- (y_tr - mu) / sd
    
    ## -------- fit --------
    fit <- tryCatch(
      Arima(y_tr_sc, order = order, seasonal = seasonal),
      error = function(e) NULL
    )
    if(is.null(fit)) next
    
    ## -------- prediction one-step-ahead (h=1) --------
    fc <- forecast(fit, h = 1)
    
    # scaled
    pred_sc <- fc$mean[1]
    lw_sc   <- fc$lower[1]
    up_sc   <- fc$upper[1]
    
    ## -------- descaling --------
    pred[t] <- pred_sc * sd + mu
    lw[t]   <- lw_sc   * sd + mu
    up[t]   <- up_sc   * sd + mu
  }
  
  tibble::tibble(
    index = seq_len(T),
    pred = pred,
    lw = lw,
    up = up,
    model = "ARIMA"
  )
}


arima_pred <- arima_rolling_predict(
  y = prices$Aquaculture_Export_Dol,
  order = c(p=best_arima$p,
            d=best_arima$d,
            q=best_arima$q),
  seasonal = c(0,0,0),
  min_n = 5
)


#===========================================================================
# One-step-ahead ARIMAX forecasting using a rolling-origin expanding window, 
# with training-only scaling of y and exogenous variables and out-of-sample 
#evaluation at each t.
#============================================================================
library(forecast)

arimax_rolling_predict <- function(
    df,
    best_arimax,
    min_n = 5
){
  
  y <- df$Aquaculture_Export_Dol
  
  arimax_feats <- strsplit(best_arimax$features, ",")[[1]]
  arimax_feats_prices <- feature_map[arimax_feats]
  X <- df[, arimax_feats_prices, drop = FALSE]
  
  T <- nrow(df)
  
  pred <- rep(NA_real_, T)
  lw   <- rep(NA_real_, T)
  up   <- rep(NA_real_, T)
  
  for(t in 2:T){
    
    if(any(is.na(df[t, arimax_feats_prices]))) next
    
    df_tr <- df[1:(t-1), ]
    
    df_tr <- df_tr |>
      tidyr::drop_na(Aquaculture_Export_Dol)
    
    if(nrow(df_tr) < min_n) next
    
    y_tr_raw <- df_tr$Aquaculture_Export_Dol
    X_tr_raw <- df_tr[, arimax_feats_prices, drop = FALSE]
    
    y_mean <- mean(y_tr_raw)
    y_sd   <- sd(y_tr_raw)
    
    x_mean <- apply(X_tr_raw, 2, mean)
    x_sd   <- apply(X_tr_raw, 2, sd)
    
    if(y_sd == 0) next
    
    y_tr <- (y_tr_raw - y_mean) / y_sd
    X_tr <- scale(X_tr_raw, center = x_mean, scale = x_sd)
    
    fit <- tryCatch(
      {
        Arima(
          y_tr,
          order = c(best_arimax$p,
                    best_arimax$d,
                    best_arimax$q),
          seasonal = c(0,0,0),
          xreg = X_tr,
          method = "ML"
        )
      },
      error = function(e){
        message("Erro no t = ", t, ": ", e$message)
        return(NULL)
      }
    )
    
    if(is.null(fit)) next
    
    x_new <- scale(
      df[t, arimax_feats_prices, drop = FALSE],
      center = x_mean,
      scale = x_sd
    )
    
    fc <- forecast(
      fit,
      h = 1,
      xreg = x_new
    )
    
    pred[t] <- as.numeric(fc$mean[1])  * y_sd + y_mean
    lw[t]   <- as.numeric(fc$lower[1]) * y_sd + y_mean
    up[t]   <- as.numeric(fc$upper[1]) * y_sd + y_mean
  }
  
  tibble::tibble(
    index = seq_len(T),
    pred  = pred,
    lw    = lw,
    up    = up,
    model = "ARIMAX"
  )
}

arimax_pred <- arimax_rolling_predict(
  df = prices,
  best_arimax = best_arimax,
  min_n = 6
)
#----------------------------------------------------


#final data frame
final_pred <- bind_rows(
  lstm_pred,
  ff_pred,
  arima_pred,
  arimax_pred
) %>%
  mutate(date = prices$YearMonth[index],
         obs  = prices$Aquaculture_Export_Dol[index])

# write final predictions data frame
write.csv(
  final_pred,
  file = "final_predictions_all_models.csv",
  row.names = FALSE
)
#-----------------------------------------------------


my_cols <- c(
  "ARIMA"  = "#1f77b4",
  "ARIMAX" = "#2ca02c",
  "FF"     = "#d62728",
  "LSTM"   = "#9467bd"
)

# Build the plot
p6 <- ggplot(final_pred, aes(x = date)) +
  # NA blocks
  geom_rect(
    data = na_ranges,
    aes(xmin = start, xmax = end, ymin = -Inf, ymax = Inf),
    inherit.aes = FALSE,
    fill = "gray90",
    alpha = 0.5
  ) +
  # Observed time-series
  geom_line(aes(y = obs), color = "black", linewidth = 1.2) +
  geom_point(aes(y = obs), color = "black", size = 1.3) +
  # Ribbon per model
  geom_ribbon(
    aes(ymin = lw, ymax = up, fill = model),
    alpha = 0.1
  ) +
  # Prediction line per model
  geom_line(
    aes(y = pred, color = model),
    linewidth = 1.1, alpha=0.7
  ) +
  
  scale_x_date(
    breaks = seq.Date(as.Date("2013-01-01"), as.Date("2025-09-01"), by = "6 months"),
    limits = as.Date(c("2013-01-01", "2025-09-01")),
    labels = date_format("%b\n%Y"),
    expand = c(0,0)
  ) +
  labs(
    x = "Date",
    y = "Price (USD/kg)",
    color = "Model",
    fill  = "Model"
  ) +
  scale_color_manual(values = my_cols) +
  scale_fill_manual(values = my_cols)+
  theme_classic(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.margin = unit(c(0.05, 0.05, 0.05, 0.05), "mm")
  )

print(p6)
#saving as png file
ggplot2::ggsave("Prices_Prediction_Bestmodels.png",plot=p6, device = "png", units = "cm",
                width = 29, height = 17)

#====================================
#End of Price Predictions...
#====================================