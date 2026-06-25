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


if __name__ == "__main__":
	pair_y = input("Pair Y:")
	pair_x = input("Pair X:")
	start_date = input("Start date (YYYY-MM-DD):")
	end_date = input("End date (YYYY-MM-DD):")

	data = get_data(pair_y=pair_y, pair_x=pair_x, start=start_date, end=end_date)
	adf_y = adf_test(data["Y"], pair_y)
	adf_x = adf_test(data["X"], pair_x)

	if adf_y["stationary"]:
		print(f"Warning: {pair_y} already stationary.")
	if adf_x["stationary"]:
		print(f"Warning: {pair_x} already stationary.")

	eg_result = engle_granger(data["Y"], data["X"])
	print("Engle-Granger result:")
	print(eg_result)

	if not eg_result["cointegrated"]:
		print("Warning: Pair is not cointegrated.")

	beta, alpha = hedge_ratio(data["Y"], data["X"])
	print(f"beta: {beta}")
	print(f"alpha: {alpha}")
