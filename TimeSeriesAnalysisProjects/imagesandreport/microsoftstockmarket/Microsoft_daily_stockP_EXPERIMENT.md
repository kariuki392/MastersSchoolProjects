# Deep Learning Introduction and Building Blocks for Time Series: Multi-Step Forecasting of Microsoft Daily Closing Stock Prices

**Course:** STA6130Z – Time Series Analysis and Forecasting  
**Assignment:** Week 11 Group Assignment  
**Group:** Group 3 (David, Munira, Gabriel, Doris)  

---

## 1. The Forecasting Problem

### 1.1 Dataset and Source
This study examines daily equity price movements using the historical Microsoft stock market dataset (`Microsoft_Stock.csv`), sourced from public financial market records (Yahoo Finance / Kaggle historical stock archives). The dataset contains daily trading records spanning six years, from **1 April 2015 to 31 March 2021**, comprising six fields: `Date`, `Open`, `High`, `Low`, `Close`, and `Volume`, with zero missing entries.

### 1.2 Target Variable, Frequency, Observations and Forecast Horizon
The target variable is the daily closing price (`Close`, measured in US Dollars). The series operates at a **daily trading-day frequency** (excluding weekends and market holidays) and contains **1,511 total observations**. Following the project design parameters, we formulate a multi-step direct forecasting task with a **lookback window size of 28 trading days** and a **forecast horizon of 28 trading days** (approximately one calendar month of trading activity).

### 1.3 Real-World Value of the Forecast
Accurate 28-day equity price forecasts provide substantial practical value for portfolio managers, institutional investors, and corporate treasury teams. A one-month projection supports medium-term asset allocation, informs options pricing and hedging strategies against downside volatility, and assists risk desks in estimating Value-at-Risk (VaR) over monthly reporting cycles.

---

## 2. Exploring the Time Series

### 2.1 Line Plot of the Original Series
A chronological line plot of `Close` from April 2015 through March 2021 (generated in Section 2 of the accompanying notebook) illustrates the trajectory of Microsoft's share price over six years, overlaid with a 28-day rolling mean and rolling standard deviation to highlight local structural shifts.

### 2.2 Trend, Seasonality, Outliers, Variance and Irregular Movement
Exploratory analysis of the 1,511 daily observations reveals several defining statistical characteristics:
* **Trend:** The series exhibits a strong, persistent upward deterministic and stochastic trend, rising from a minimum of **$40.29** (2 April 2015) to a peak of **$244.99** (February 2021), with an overall sample mean of **$107.42** and standard deviation of **$56.70**.
* **Seasonality:** Unlike retail sales or utility loads, daily equity prices display no rigid calendar seasonality. Minor quarterly fluctuations align loosely with corporate earnings announcements rather than fixed seasonal cycles.
* **Outliers:** Applying the standard Interquartile Range ($1.5 \times \text{IQR}$) rule across the full series flags **0 global outliers**, as price appreciation occurred progressively over multiple years rather than via isolated single-day spikes.
* **Changing Variance (Heteroscedasticity):** Variance increases substantially with the price level. The 28-day rolling standard deviation expands from **$0.29** during low-price periods in 2015 to **$16.98** during high-price periods in 2020–2021.
* **Sudden Changes and Irregular Movement:** Notable structural breaks occur in February–March 2020 (sharp COVID-19 market drawdown followed by rapid recovery) alongside continuous daily random-walk noise driven by macroeconomic news.

---

## 3. Preparing the Data for Deep Learning

### 3.1 Chronological Train-Test Split
The dataset was partitioned strictly chronologically using an **80/20 split** without shuffling:
* **Training Set (80%):** First **1,208 observations** (1 April 2015 to 16 January 2020), further subdivided chronologically into 85% inner training sequences and 15% validation sequences for early stopping.
* **Test Set (20%):** Final **303 observations** (17 January 2020 to 31 March 2021).

Preserving temporal order is mandatory in time series forecasting. Random shuffling leaks future market regimes into training batches, destroys temporal autocorrelation, and produces overly optimistic error estimates that fail in live deployment.

### 3.2 Scaling Fitted on the Training Set Only
Neural networks rely on gradient-based optimization and perform poorly when input magnitudes vary widely. We applied `MinMaxScaler(feature_range=(0, 1))` fitted **exclusively on the training set** (`train_raw`), then used those fitted bounds to transform the test set. Fitting the scaler on the entire dataset would leak future price maxima (such as 2021 prices exceeding $240) into the training normalization parameters, violating out-of-sample integrity.

### 3.3 Sliding Window Construction (Window Size = 28 Days)
To convert the univariate sequence into supervised input-output pairs, we constructed overlapping sliding windows with **window size $W = 28$** and **forecast horizon $H = 28$**. Each input vector $\mathbf{x}_t = [y_{t-27}, \dots, y_t]$ maps to a multi-step target vector $\mathbf{y}_t = [y_{t+1}, \dots, y_{t+28}]$. To forecast the very first test window without look-ahead bias, the final 28 scaled observations from the training set were prepended to the test sequence, yielding **1,153 training windows** and **276 out-of-sample test windows**.

---

## 4. Baseline Model

### 4.1 Choice of Baseline Forecast
We implemented a **Naive Persistence Forecast** as our benchmark. For every 28-day test window, the baseline projects the last observed closing price at the forecast origin ($y_t$) flatly across all 28 future trading days ($\hat{y}_{t+h} = y_t$ for $h = 1, \dots, 28$). In financial time series, where prices closely follow a random walk / martingale process, last-value persistence is a theoretically grounded and notoriously difficult benchmark to beat.

### 4.2 Why a Baseline Matters
Deep learning architectures introduce substantial computational overhead, hyperparameter sensitivity, and black-box complexity. A neural network should never be adopted merely because it is sophisticated; comparing against a transparent baseline verifies whether the network extracts genuine predictive signal beyond simple persistence.

---

## 5. Deep Learning Model

### 5.1 Model Selection and Suitability
Our primary deep learning model is a **Long Short-Term Memory (LSTM)** recurrent neural network. Standard feed-forward networks treat lagged inputs as unordered features, whereas LSTMs maintain an internal cell state regulated by forget, input, and output gates. This gated memory structure enables the network to process ordered 28-day sequences, retain medium-term momentum trends, and filter out high-frequency daily market noise.

### 5.2 Architecture and Training Setup
The LSTM network was built in TensorFlow/Keras with the following configuration:
* **Input Layer:** Shape `(28, 1)` representing 28 sequential trading days.
* **Recurrent Layer:** `LSTM(64, activation='tanh')` to capture sequential temporal dependencies.
* **Regularization:** `Dropout(0.1)` to mitigate overfitting on training trajectories.
* **Dense Output Head:** `Dense(32, activation='relu')` followed by a linear output layer `Dense(28)` generating all 28 horizon steps simultaneously.
* **Optimization:** Trained using the Adam optimizer (`learning_rate=0.001`), Mean Squared Error (MSE) loss, batch size 32, and `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`.

---

## 6. Optional Extension: Second Deep Learning Model

### 6.1 Comparison of LSTM and GRU
To evaluate architectural efficiency, we trained a **Gated Recurrent Unit (GRU)** network as a second deep learning model using identical windowing, scaling, layer widths (`GRU(64)`), dropout (`0.1`), and early stopping parameters. Unlike LSTMs, GRUs merge the cell and hidden states into a single state vector controlled by reset and update gates, reducing trainable parameter count and accelerating convergence on moderately sized datasets (1,511 rows).

---

## 7. Model Evaluation

### 7.1 Error Metrics (MAE, RMSE, MAPE)
All scaled predictions were inverted back to US Dollars prior to evaluation across all $276 \times 28$ out-of-sample test predictions using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE):

| Model | MAE ($ USD) | RMSE ($ USD) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **Baseline (Naive Persistence)** | **10.1542** | **13.3459** | **5.29%** |
| **GRU Network (Extension)** | 10.6066 | 13.7163 | 5.51% |
| **LSTM Network (Primary)** | 25.1873 | 27.1970 | 12.27% |

### 7.2 Actual versus Predicted Values
Comparing actual versus predicted trajectories over the 2020–2021 test period reveals a critical insight into non-stationary financial forecasting. While the GRU closely tracks the Naive baseline (MAE of $10.61 vs. $10.15, MAPE of 5.51% vs. 5.29%), the LSTM exhibits substantial downward bias (MAE of $25.19). Because the test set encompasses an unprecedented upward rally ($160 to $245) that lies entirely above the training set's upper bound ($40 to $166), neural networks using bounded `tanh` activations struggle to extrapolate unseen price levels.

---

## 8. Interpreting Training and Validation Results

### 8.1 Training and Validation Loss Curves
Inspecting the MSE learning curves confirms clean optimization mechanics: training loss declines steadily during initial epochs before plateauing, and early stopping halted training at **epoch 58 for the LSTM** and **epoch 24 for the GRU**, restoring optimal validation weights.

### 8.2 Signs of Learning and Overfitting
Both models learned smooth representations of local price momentum without erratic divergence in validation loss. However, the sharp gap between validation loss (evaluated on 2019 prices within the scaled `[0, 1]` range) and test error (evaluated on 2020–2021 prices exceeding `1.0` after scaling) reflects **distribution shift (covariate/target drift)** rather than classical parameter overfitting.

### 8.3 Forecast Behaviour: Trend, Seasonality and Smoothness
Both deep learning forecasts produce smooth 28-day trajectories that capture general local direction but dampen sharp daily volatility. The LSTM under-predicts the upper test regime because its `tanh` recurrent activations saturate near the ceiling of the training scale, whereas the simpler GRU generalizes more flexibly across the shifted range.

---

## 9. Limitations and Recommendations

### 9.1 Limitations
1. **Non-Stationarity and Bounded Scaling:** `MinMaxScaler` maps training prices ($40.29–$166.17) to `[0, 1]`. When test prices surge above $200, scaled inputs exceed `1.3`, causing recurrent layers to saturate and under-predict.
2. **Univariate Scope:** Relying solely on historical closing prices omits key external drivers such as trading volume, macroeconomic interest rates, sector indices, and earnings surprises.
3. **Sample Size:** 1,511 daily observations yield 1,153 training sequences, which is relatively compact for multi-parameter deep recurrent architectures.

### 9.2 Suggested Improvements
* **Target Differencing / Log-Returns:** Transform raw prices into daily percentage returns or log-returns ($r_t = \ln(P_t / P_{t-1})$) prior to windowing. Returns are stationary, zero-centered, and immune to upward price-level drift.
* **Multivariate Feature Expansion:** Incorporate `Volume`, high-low intraday spreads, and rolling volatility indicators as additional input channels.
* **Hybrid Architectures:** Benchmark 1D CNN-GRU hybrids and gradient boosted trees (XGBoost/LightGBM) on differenced features.

### 9.3 Final Recommendation
We recommend **against deploying the raw-price LSTM or GRU models directly in production**, as neither outperformed the Naive Persistence baseline ($10.15 MAE) under strong upward price drift. However, the **GRU architecture**, once retrained on stationary log-returns rather than raw price levels, is recommended as the preferred deep learning candidate due to its superior generalization and lower parameter footprint.

---

## 10. Group Contribution Statement

All members of Group 3 collaborated equally in dataset selection, experimental design, code verification, and final report review:

| Member Name | Assigned Sections | Key Contributions |
| :--- | :--- | :--- |
| **David** | Sections 1, 9, 10 | Defined the forecasting problem, real-world context, limitations, recommendations, and compiled the final submission. |
| **Munira** | Sections 3, 4 | Implemented the chronological 80/20 split, leakage-free `MinMaxScaler`, 28-day sliding window generator, and Naive baseline. |
| **Gabriel** | Sections 5, 7 | Designed, trained, and evaluated the primary LSTM model, computed MAE/RMSE/MAPE metrics, and generated forecast plots. |
| **Doris** | Sections 2, 6, 8 | Conducted exploratory time series analysis, implemented the secondary GRU extension, and interpreted loss curves and overfitting behavior. |

---

## 11. References
1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of EMNLP*, 1724–1734.
3. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
4. Microsoft Stock Historical Dataset (`Microsoft_Stock.csv`). Daily OHLCV trading records (April 2015 – March 2021).