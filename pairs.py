import pandas as pd
import yfinance as yf
import numpy as np
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.api import OLS, add_constant
import matplotlib.pyplot as plt
from itertools import combinations

def get_data(pair_y: str, pair_x: str, start: str, end: str) -> pd.DataFrame:
	"""
		Fetches daily close prices for two forex pairs between start and end dates.

		Parameters:
			pair_y (str): Ticker symbol for the dependent pair.
			pair_x (str): Ticker symbol for the independent pair.
			start (str): Start date in YYYY-MM-DD format.
			end (str): End date in YYYY-MM-DD format.

		Returns:
			Returns: pd.DataFrame: DataFrame with exactly two columns, Y and X, indexed by DatetimeIndex.
			The columns are daily close data for given pairs.

		Raises:
			ValueError: If the cleaned dataset has fewer than 252 rows.
	"""
	y_data = yf.download(pair_y, start=start, end=end, progress=False)
	x_data = yf.download(pair_x, start=start, end=end, progress=False)

	y_close = y_data['Close'].squeeze()
	x_close = x_data['Close'].squeeze()

	combined = pd.DataFrame({
		"Y": y_close,
		"X": x_close
	})
	combined.dropna(inplace=True)
	combined.index = pd.to_datetime(combined.index)

	if len(combined) < 252:
		raise ValueError(f"Dataset is too small. Required: >=252, your dataset: {len(combined)}.")
	return combined

def adf_test(series: pd.Series, name: str) -> dict:
	"""
		Performs the Augmented Dickey-Fuller (ADF) test to check for stationarity.

		Parameters:
			series (pd.Series): The time series data to be tested.
			name (str): Label or identifier for the series (e.g., 'Y' or 'X').

		Returns:
			dict: A dictionary containing test results:
				- 'p_value' (float): The p-value of the test.
				- 'adf_stat' (float): The calculated test statistic.
				- 'stationary' (bool): True if the series is stationary (p < 0.05), False otherwise.
				- 'name' (str): The provided name of the series.
	"""
	series = series.dropna()
	adf_test_result = adfuller(series)
	adf_stat = adf_test_result[0]
	p_value = adf_test_result[1]
	stationary = p_value < 0.05
	return {
		"p_value": float(p_value),
		"adf_stat": float(adf_stat),
		"stationary": bool(stationary),
		"name": name,
	}

def engle_granger(y: pd.Series, x: pd.Series) -> dict:
	"""
		Performs the Engle-Granger two-step cointegration test between two series.

		Parameters:
			y (pd.Series): The dependent variable time series.
			x (pd.Series): The independent variable time series.

		Returns:
			dict: A dictionary containing cointegration test results:
				- 'p_value' (float): The p-value of the cointegration test.
				- 'test_stat' (float): The test statistic.
				- 'critical_5pct' (float): The 5% critical value threshold for the test.
				- 'cointegrated' (bool): True if pairs are cointegrated (p < 0.05), False otherwise.
	"""
	coint_test_result = coint(y, x)
	test_stat = coint_test_result[0]
	p_value = coint_test_result[1]
	critical_5pct = coint_test_result[2][1]
	cointegrated = p_value < 0.05
	return {
		"p_value": float(p_value),
		"test_stat": float(test_stat),
		"critical_5pct": float(critical_5pct),
		"cointegrated": bool(cointegrated),
	}

def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
	"""
		Estimates the hedge ratio between two price series using OLS regression.

		The function fits the linear model:

			Y = alpha + beta * X + epsilon

		where:
			- Y is the dependent price series.
			- X is the independent price series.
			- alpha is the intercept of the regression.
			- beta is the hedge ratio.
			- epsilon is the residual error.

		In pairs trading, beta indicates how many units of X are needed
		to hedge one unit of Y. The resulting beta and alpha are later
		used to compute the spread:

			spread = Y - beta * X - alpha

		Parameters:
			y (pd.Series): Dependent price series.
			x (pd.Series): Independent price series used as the hedge leg.

		Returns:
			tuple[float, float]: A tuple containing:
				- beta (float): The hedge ratio estimated by OLS.
				- alpha (float): The intercept of the regression.

		Notes:
			The function prints the R-squared value of the fitted model.
			If R-squared is below 0.80, a warning is printed because the
			linear relationship between Y and X may be weak.
	"""
	x_with_constant = add_constant(x)
	model = OLS(y, x_with_constant).fit()
	
	alpha = model.params['const']
	beta = model.params['X']
	r_squared = model.rsquared

	print(f"R-Squared: {r_squared}")

	if r_squared < 0.80:
		print(f"Warning: Low explanatory power. R-squared: {r_squared:.4f}")
	
	return (float(beta), float(alpha))

def compute_spread(y, x, beta, alpha) -> pd.Series:
	"""
		Computes the residual spread between two price series using the fitted OLS hedge ratio.

		The spread is defined as:

		```
		spread = Y - beta * X - alpha
		```

		where:
		- Y is the dependent price series.
		- X is the independent price series.
		- beta is the hedge ratio estimated by OLS.
		- alpha is the intercept estimated by OLS.

		In pairs trading, the spread represents the deviation from the long-run equilibrium
		relationship between Y and X. A stationary spread is required for the mean-reversion
		assumption to be statistically valid.

		Parameters:
		y (pd.Series): Dependent price series.
		x (pd.Series): Independent price series.
		beta (float): Hedge ratio estimated by OLS.
		alpha (float): Intercept estimated by OLS.

		Returns:
		pd.Series: The computed residual spread.

		Raises:
		RuntimeError: If the spread is non-stationary according to the ADF test.
	"""
	spread = y - x * beta - alpha
	adf_spread = adf_test(spread, "spread_adf_test")
	if not adf_spread["stationary"]:
		raise RuntimeError("Spread is non-stationary. Strategy has no statistical basis.")
	return spread

def compute_zscore(spread: pd.Series, window: int) -> pd.Series:
	"""
		Computes a rolling z-score for a stationary spread series using only past information.

		The z-score measures how many rolling standard deviations the current spread is
		away from its recent historical mean. It is defined as:

			z_t = (S_t - rolling_mean_{t-1}) / rolling_std_{t-1}

		where:
			- S_t is the current spread value.
			- rolling_mean_{t-1} is the mean of the previous `window` spread observations.
			- rolling_std_{t-1} is the standard deviation of the previous `window` spread observations.

		The rolling mean and rolling standard deviation are shifted by one period to avoid
		using the current spread value in its own normalization. This helps prevent
		look-ahead bias when the z-score is later used to generate trading signals.

		Parameters:
			spread (pd.Series): The stationary residual spread series.
			window (int): The rolling lookback window used to estimate recent mean and volatility.

		Returns:
			pd.Series: A time-indexed z-score series. The first values will be NaN until
			enough historical observations are available.

		Notes:
			This function does not generate trading signals. It only normalizes the spread.
			Entry and exit decisions should be handled separately by a signal-generation
			function.
	"""
	rolling_mean = spread.rolling(window=window).mean().shift(1)
	rolling_std = spread.rolling(window=window).std().shift(1)
	z_score = (spread - rolling_mean) / rolling_std

	return z_score

def generate_signals(zscore, entry=2.0, exit_thresh=0.5) -> pd.Series:
	"""
		Generates spread trading positions from a rolling z-score series.

		The function converts z-score values into a position series using
		entry and exit thresholds:

			z < -entry      -> long spread position  (+1)
			z > entry       -> short spread position (-1)
			|z| < exit      -> close position        (0)

		The function keeps track of the current position through time. Once a
		position is opened, it remains active until the z-score returns inside
		the exit band. While a position is active, opposite entry signals are
		ignored; only the exit condition is checked.

		Parameters:
			zscore (pd.Series): Time-indexed z-score series of the spread.
			entry (float): Entry threshold for opening long or short spread positions.
			exit_thresh (float): Exit threshold. The position is closed when the
				z-score is between -exit_thresh and +exit_thresh.

		Returns:
			pd.Series: Time-indexed position series with the same index as `zscore`.
				Values are:
					+1 for long spread,
					-1 for short spread,
					0 for no active position.

		Notes:
			The returned positions represent spread-level exposure, not individual
			leg orders. Conversion into Y and X positions should be handled separately
			in the backtest or strategy layer.

			For look-ahead-safe backtesting, these positions should be shifted by one
			period before being applied to returns.
	"""
	positions = pd.Series(index=zscore.index, dtype=int)
	current_position = 0
	for date, z in zscore.items():
		if current_position == 0:
			if z < -entry:
				current_position = 1
			elif z > entry:
				current_position = -1
		elif current_position != 0:
			if -exit_thresh < z < exit_thresh:
				current_position = 0
		positions.loc[date] = current_position

	return positions

def backtest(df: pd.DataFrame, signals: pd.Series, beta, cost=0.0001) -> dict:
	"""
		Backtests a spread trading strategy using generated spread-level position signals.

		The function converts Y and X price series into daily returns, combines them into
		a spread return using the hedge ratio, and applies the trading signals with a
		one-period delay to avoid look-ahead bias.

		The spread return is calculated as:

			spread_return = Y_return - beta * X_return

		The strategy return is calculated by multiplying the shifted position by the
		spread return and subtracting transaction costs when the active position changes.

		Parameters:
			df (pd.DataFrame): DataFrame containing price columns:
				- "Y": dependent asset price series
				- "X": independent asset price series
			signals (pd.Series): Time-indexed position series generated by
				`generate_signals`. Values should be:
					+1 for long spread,
					-1 for short spread,
					0 for flat.
			beta (float): Hedge ratio estimated from OLS regression.
			cost (float): Transaction cost applied whenever the active position changes.
				Default is 0.0001.

		Returns:
			dict: Dictionary containing backtest results:
				- "daily_returns" (pd.Series): Net daily strategy returns after costs.
				- "cumulative" (pd.Series): Cumulative equity curve starting from 1.
				- "total_return" (float): Total strategy return over the full period.
				- "sharpe_ratio" (float): Annualized Sharpe ratio based on daily returns.
				- "max_drawdown" (float): Maximum peak-to-trough drawdown.
				- "n_trades" (int): Number of new position entries.

		Notes:
			Signals are shifted by one period before being applied to returns. This means
			a signal generated at time t is traded from time t+1 onward, which prevents
			using same-day closing information to earn same-day returns.

			This is a simplified spread-level backtest. It does not yet model realistic
			FX execution, bid/ask spread, slippage, margin, or separate leg-level PnL.
	"""
	y_return = df['Y'] / df['Y'].shift(1) - 1
	x_return = df['X'] / df['X'].shift(1) - 1
	spread_return = y_return - beta * x_return
	
	active_positions = signals.shift(1).fillna(0)
	gross_return = active_positions * spread_return
	position_change = active_positions.diff().abs().fillna(0)
	transaction_cost = position_change * cost
	daily_return = gross_return - transaction_cost
	daily_return = daily_return.fillna(0)
	cumulative = (1 + daily_return).cumprod()
	running_max = cumulative.cummax()
	drawdown = cumulative / running_max - 1
	max_drawdown = drawdown.min()
	previous_signal = signals.shift(1).fillna(0)
	entry_events = (previous_signal == 0) & (signals != 0)
	n_trades = int(entry_events.sum())
	return_std = daily_return.std()

	if return_std == 0 or np.isnan(return_std):
		sharpe_ratio = 0
	else:
		sharpe_ratio = daily_return.mean() / return_std * np.sqrt(252)

	return {
		"daily_returns": daily_return,
		"cumulative": cumulative,
		"total_return": cumulative.iloc[-1] - 1,
		"sharpe_ratio": sharpe_ratio,
		"max_drawdown": max_drawdown,
		"n_trades": n_trades,
	}

def plot_strategy(df, spread, zscore, signals, results):
	"""
		Plots a four-panel visual report for the pairs trading strategy.

		The report includes:
			1. Normalized Y and X prices with entry/exit markers.
			2. The residual spread with entry/exit markers.
			3. Rolling z-score with entry, exit, and mean-reversion threshold lines.
			4. Cumulative strategy returns from the backtest.

		Parameters:
			df (pd.DataFrame): DataFrame containing price columns:
				- "Y": dependent asset price series
				- "X": independent asset price series
			spread (pd.Series): Residual spread series computed from:
				Y - beta * X - alpha.
			zscore (pd.Series): Rolling z-score series of the spread.
			signals (pd.Series): Time-indexed spread position series. Values should be:
				+1 for long spread,
				-1 for short spread,
				0 for flat.
			results (dict): Backtest result dictionary returned by `backtest`.
				Must contain the "cumulative" equity curve.

		Returns:
			None

		Side Effects:
			Saves the generated figure as "statarb_report.png" and displays it.

		Notes:
			Entry and exit markers are based on changes in the signal series:
				0  -> +1  long spread entry
				0  -> -1  short spread entry
				+1/-1 -> 0 exit

			Markers show the signal date, not the execution date. In the backtest,
			positions are shifted by one period before being applied to returns.
	"""
	fig, axes = plt.subplots(4, 1, figsize=(12,10), sharex=True)
	normalized_y = df['Y'] / df['Y'].iloc[0]
	normalized_x = df['X'] / df['X'].iloc[0]
	previous_signal = signals.shift(1).fillna(0)
	long_entries = (previous_signal == 0) & (signals == 1)
	short_entries = (previous_signal == 0) & (signals == -1)
	exits = (previous_signal != 0) & (signals == 0)
	
	axes[0].plot(normalized_y.index, normalized_y, label="Y")
	axes[0].plot(normalized_x.index, normalized_x, label="X")
	axes[0].scatter(
		normalized_y.index[long_entries],
		normalized_y[long_entries],
		marker="^",
		label="Long Spread Entry"
	)
	axes[0].scatter(
		normalized_y.index[short_entries],
		normalized_y[short_entries],
		marker="v",
		label="Short Spread Entry"
	)
	axes[0].scatter(
		normalized_y.index[exits],
		normalized_y[exits],
		marker="X",
		label="Exit"
	)
	axes[0].set_title("Normalized Prices")
	axes[0].legend()

	axes[1].plot(spread.index, spread)
	axes[1].axhline(spread.mean(), linestyle="--", label="Spread Mean")
	axes[1].scatter(
		spread.index[long_entries],
		spread[long_entries],
		marker="^",
		label="Long Entry"
	)
	axes[1].scatter(
		spread.index[short_entries],
		spread[short_entries],
		marker="v",
		label="Short Entry"
	)
	axes[1].scatter(
		spread.index[exits],
		spread[exits],
		marker="X",
		label="Exit"
	)
	axes[1].set_title("Spread")
	axes[1].legend()

	axes[2].plot(zscore.index, zscore, label="Z-Score")
	axes[2].scatter(
		zscore.index[long_entries],
		zscore[long_entries],
		marker="^",
		label="Long Entry"
	)
	axes[2].scatter(
		zscore.index[short_entries],
		zscore[short_entries],
		marker="v",
		label="Short Entry"
	)
	axes[2].scatter(
		zscore.index[exits],
		zscore[exits],
		marker="X",
		label="Exit"
	)
	axes[2].axhline(-2, linestyle="--")
	axes[2].axhline(2, linestyle="--")
	axes[2].axhline(0.5, linestyle=":")
	axes[2].axhline(-0.5, linestyle=":")
	axes[2].axhline(0)
	axes[2].axhspan(2, zscore.max(), alpha=0.1, label="Short Entry Zone")
	axes[2].axhspan(zscore.min(), -2, alpha=0.1, label="Long Entry Zone")
	axes[2].axhspan(-0.5, 0.5, alpha=0.1, label="Exit Zone")
	axes[2].set_title("Z-Score")
	axes[2].legend()

	axes[3].plot(results["cumulative"].index, results["cumulative"])
	axes[3].axhline(1, linestyle="--")
	axes[3].set_title(
	f'Cumulative Returns | Sharpe: {results["sharpe_ratio"]:.2f} | '
	f'Max DD: {results["max_drawdown"]:.2%} | Trades: {results["n_trades"]}'
)

	plt.tight_layout()
	plt.savefig("pairs_result.png")
	plt.show()

def walk_forward(df, train_size, test_size, step) -> dict:
	"""
		Performs walk-forward validation for the pairs trading strategy.

		The function splits the price data into rolling train/test windows. For each
		fold, it fits the hedge ratio only on the training window, computes spread
		statistics only from the training spread, and applies those frozen parameters
		to the following out-of-sample test window.

		Each fold is skipped if the training data does not satisfy the statistical
		requirements for pairs trading: raw series should be non-stationary, the pair
		should be cointegrated, and the training spread should be stationary.

		Parameters:
			df (pd.DataFrame): Price DataFrame containing "Y" and "X" columns.
			train_size (int): Number of observations used for each training window.
			test_size (int): Number of observations used for each test window.
			step (int): Number of observations to move the window forward after each fold.

		Returns:
			dict: Walk-forward validation results containing:
				- "daily_returns": Combined out-of-sample daily returns.
				- "combined_total_return": Total return of the combined out-of-sample curve.
				- "cumulative": Combined out-of-sample cumulative return curve.
				- "mean_total_return": Average total return across valid folds.
				- "mean_sharpe": Average Sharpe ratio across valid folds.
				- "n_folds": Number of valid traded folds.
				- "fold_results": List of individual fold backtest result dictionaries.
				- "skipped_folds": Number of folds skipped due to invalid statistical conditions.

		Notes:
			This function is designed to reduce in-sample bias. No hedge ratio or spread
			statistics are estimated from the test window before generating test signals.
	"""
	start = 0
	backtest_folds = []
	skipped_folds = 0

	while start + train_size + test_size <= len(df):
		train_start = start
		train_end = start + train_size

		train_df = df.iloc[train_start: train_end]
		test_df = df.iloc[train_end: (train_end + test_size)]

		x = train_df["X"]
		x_with_constant = add_constant(x)
		y = train_df["Y"]

		adf_result_y = adf_test(y,"train_Y")
		adf_result_x = adf_test(x, "train_X")
		eg_result = engle_granger(y, x)

		if adf_result_y["stationary"]:
			start += step
			skipped_folds += 1
			continue

		if adf_result_x["stationary"]:
			start += step
			skipped_folds += 1
			continue

		if not eg_result["cointegrated"]:
			start += step
			skipped_folds += 1
			continue

		model = OLS(y, x_with_constant).fit()
		alpha = model.params['const']
		beta = model.params['X']

		train_spread = train_df["Y"] - beta * train_df["X"] - alpha
		train_spread_adf = adf_test(train_spread, "train_spread")

		if not train_spread_adf["stationary"]:
			start += step
			skipped_folds += 1
			continue

		train_spread_mean = train_spread.mean()
		train_spread_std = train_spread.std()
		if train_spread_std == 0:
			start += step
			skipped_folds += 1
			continue

		test_spread = test_df["Y"] - beta * test_df["X"] - alpha

		test_zscore = (test_spread - train_spread_mean) / train_spread_std

		test_signals = generate_signals(test_zscore)

		backtest_folds.append(backtest(test_df, test_signals, beta))

		start += step
	
	if not backtest_folds:
		print("Unexpected error in walk forward test. Folds returned empty.")
		raise SystemExit

	combined_daily_returns = pd.concat(
	[fold["daily_returns"] for fold in backtest_folds]
	).sort_index()

	combined_cumulative = (1 + combined_daily_returns).cumprod()
	mean_total_return = np.mean([fold["total_return"] for fold in backtest_folds])
	mean_sharpe = np.mean([fold["sharpe_ratio"] for fold in backtest_folds])

	return {
		"daily_returns": combined_daily_returns,
		"combined_total_return": combined_cumulative.iloc[-1] - 1,
		"cumulative": combined_cumulative,
		"mean_total_return": mean_total_return,
		"mean_sharpe": mean_sharpe,
		"n_folds": len(backtest_folds),
		"fold_results": backtest_folds,
		"skipped_folds": skipped_folds,
	}

def calculate_half_life(spread: pd.Series) -> float:
	df_hl = pd.DataFrame({
		"current": spread,
		"lag": spread.shift(1)
	}).dropna()

	x = add_constant(df_hl["lag"])
	y = df_hl["current"]
	model = OLS(y, x).fit()
	rho = model.params["lag"]

	if abs(rho) <= 0 or abs(rho) >= 1:
		return np.nan

	half_life = -np.log(2) / np.log(abs(rho))

	return float(half_life)

def pairs_scanner(universe, start, end, p_thresh) -> list[tuple]:
	results = []
	for pair_y, pair_x in combinations(universe, 2):
		try:
			df = get_data(pair_y=pair_y, pair_x=pair_x, start=start, end=end)
			y = df["Y"]
			x = df["X"]
			adf_test_y = adf_test(y, pair_y)
			adf_test_x = adf_test(x, pair_x)
			eg_result = engle_granger(y, x)

			if adf_test_y["stationary"]:
				raise RuntimeError(f"{pair_y} is stationary.")

			if adf_test_x["stationary"]:
				raise RuntimeError(f"{pair_x} is stationary.")

			if eg_result["p_value"] >= p_thresh:
				raise RuntimeError(f"Pairs are not cointegrated.")
			
			beta, alpha = hedge_ratio(y, x)
			spread = compute_spread(y, x, beta, alpha)
			half_life = calculate_half_life(spread)
			
			if not np.isfinite(half_life):
				raise RuntimeError("Half life is invalid.")
			if not (5 < half_life < 60):
				raise RuntimeError("Half life is not in expected values.")
			
			results.append((pair_y, pair_x, eg_result["p_value"], beta, alpha, half_life))

		except Exception as e:
			print(f"Skipped {pair_y}/{pair_x}: {e}")

	results.sort(key=lambda row: row[2])

	return results

if __name__ == "__main__":
	PAIR_Y = "GBPUSD=X"
	PAIR_X = "USDCHF=X"
	START = "2024-01-01"
	END = "2026-06-26"

	ZSCORE_WINDOW = 20
	TRANSACTION_COST = 0.001

	TRAIN_SIZE = 252
	TEST_SIZE = 63
	STEP = 63

	UNIVERSE = [
		"EURUSD=X",
		"GBPUSD=X",
		"USDCHF=X",
		"AUDUSD=X",
		"NZDUSD=X",
		"USDCAD=X",
		"EURGBP=X",
		"EURCHF=X",
		"EURAUD=X",
		"AUDNZD=X",
		"GBPCHF=X",
		"CADCHF=X",
	]

	print("-----Loading Data-----")
	data = get_data(PAIR_Y, PAIR_X, START, END)

	print("-----Statistical Tests-----")
	adf_y = adf_test(data["Y"], PAIR_Y)
	adf_x = adf_test(data["X"], PAIR_X)

	if adf_y["stationary"]:
		print(f'{adf_y["name"]} is stationary. Tests skipped.')
		raise SystemExit

	if adf_x["stationary"]:
		print(f'{adf_x["name"]} is stationary. Tests skipped.')
		raise SystemExit

	eg = engle_granger(data["Y"], data["X"])

	if not eg["cointegrated"]:
		print("Pair is not cointegrated. Tests skipped.")
		raise SystemExit

	print(f'ADF {PAIR_Y} p-value: {adf_y["p_value"]:.4f}')
	print(f'ADF {PAIR_X} p-value: {adf_x["p_value"]:.4f}')
	print(f'Engle-Granger p-value: {eg["p_value"]:.4f}')

	print("-----Building Strategy-----")
	beta, alpha = hedge_ratio(data["Y"], data["X"])
	spread = compute_spread(data["Y"], data["X"], beta, alpha)
	zscore = compute_zscore(spread, ZSCORE_WINDOW)
	signals = generate_signals(zscore)

	backtest_results = backtest(
		data,
		signals,
		beta,
		cost=TRANSACTION_COST
	)

	walk_forward_results = walk_forward(
		data,
		train_size=TRAIN_SIZE,
		test_size=TEST_SIZE,
		step=STEP
	)

	print("-----Backtest Results-----")
	print(f'Total return: {backtest_results["total_return"]:.2%}')
	print(f'Max drawdown: {backtest_results["max_drawdown"]:.2%}')
	print(f'N trades: {backtest_results["n_trades"]}')
	print(f'Sharpe ratio: {backtest_results["sharpe_ratio"]:.4f}')

	plot_strategy(data, spread, zscore, signals, backtest_results)

	print("-----Walk Forward Results-----")
	print(f'WF Combined Return: {walk_forward_results["combined_total_return"]:.2%}')
	print(f'WF Mean Fold Return: {walk_forward_results["mean_total_return"]:.2%}')
	print(f'WF Mean Sharpe: {walk_forward_results["mean_sharpe"]:.4f}')
	print(f'WF Folds: {walk_forward_results["n_folds"]}')
	print(f'WF Skipped: {walk_forward_results["skipped_folds"]}')

	print("-----Pairs Scanner Results-----")
	scanner_results = pairs_scanner(
		UNIVERSE,
		start=START,
		end=END,
		p_thresh=0.05
	)

	if not scanner_results:
		print("No eligible pairs found.")
	else:
		for pair_y, pair_x, p_value, beta, alpha, half_life in scanner_results:
			print(
				f"{pair_y}/{pair_x} | "
				f"p-value: {p_value:.4f} | "
				f"beta: {beta:.4f} | "
				f"alpha: {alpha:.4f} | "
				f"half-life: {half_life:.2f}"
			)