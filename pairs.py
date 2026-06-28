import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.api import OLS, add_constant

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

if __name__ == "__main__":
	data = get_data("EURUSD=X", "USDCHF=X", "2023-01-01", "2026-06-26")

	adf_y = adf_test(data['Y'], "EURUSD")
	adf_x = adf_test(data['X'], "USDCHF")
	if adf_x["stationary"]:
		print(f'{adf_x["name"]} is stationary.')
	if adf_y["stationary"]:
		print(f'{adf_y["name"]} is stationary.')

	beta, alpha = hedge_ratio(data["Y"], data["X"])
	spread = compute_spread(data["Y"], data["X"], beta, alpha)
	zscore = compute_zscore(spread, 20)

	positions = generate_signals(zscore=zscore)

	debug = pd.DataFrame({
		"zscore": zscore,
		"position": positions
	})

	print(debug.loc["2026-04-05":"2026-06-26"])

