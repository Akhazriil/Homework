"""Лабораторная работа 5: биномиальная модель и модель Блэка-Шоулза.

Данные: локальные CSV PLZL и SNGS из папки DAF/data.
Сетевые запросы не используются.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, shapiro


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
RESULTS_DIR = BASE_DIR / "results"

ASSETS = ("PLZL", "SNGS")
PRICE_COUNT = 400
MAX_GAP_DAYS = 4
PLZL_SCALE_DATE = pd.Timestamp("2025-03-27")
PLZL_SCALE_FACTOR = 10.18

TRADING_DAYS = 252
RISK_FREE_RATE = 0.05
MATURITY = 0.5
LATTICE_STEPS = 4
STEP_COUNTS = (4, 10, 25, 50, 100, 250, 500, 1000)


def load_asset(ticker: str) -> dict[str, object]:
    """Загружает цены, считает лог-доходности и их нормальные параметры."""
    if ticker not in ASSETS:
        raise ValueError(f"Неизвестная акция: {ticker}")

    path = DATA_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    prices = pd.read_csv(path, parse_dates=["date"])
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = (
        prices.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
    )
    prices = prices.loc[prices["close"] > 0].copy()

    # В PLZL 27.03.2025 меняется масштаб котировки: старые цены нужно привести
    # к масштабу новых цен до расчёта доходностей.
    if ticker == "PLZL":
        old_rows = prices["date"] < PLZL_SCALE_DATE
        prices.loc[old_rows, "close"] /= PLZL_SCALE_FACTOR

    prices = prices.tail(PRICE_COUNT).copy().reset_index(drop=True)
    prices["log_return"] = np.log(prices["close"] / prices["close"].shift(1))

    # Не считаем доходность через пропуск в несколько календарных дней.
    gaps = prices["date"].diff().dt.days
    prices.loc[gaps > MAX_GAP_DAYS, "log_return"] = np.nan

    returns = prices["log_return"].dropna().to_numpy(dtype=float)
    if len(returns) < 252:
        raise ValueError(f"Для {ticker} получено меньше 252 доходностей")

    stat, p_value = shapiro(returns)
    a = float(returns.mean())
    sigma_daily = float(returns.std(ddof=1))
    sigma_annual = float(sigma_daily * np.sqrt(TRADING_DAYS))
    s0 = float(prices["close"].iloc[-1])

    return {
        "ticker": ticker,
        "prices": prices,
        "returns": returns,
        "return_count": int(len(returns)),
        "shapiro_stat": float(stat),
        "shapiro_p": float(p_value),
        "a": a,
        "sigma_daily": sigma_daily,
        "sigma_annual": sigma_annual,
        "s0": s0,
        "date_start": prices["date"].iloc[0].date().isoformat(),
        "date_end": prices["date"].iloc[-1].date().isoformat(),
    }


def crr_parameters(
    s0: float,
    sigma: float,
    r: float,
    t: float,
    n: int,
) -> dict[str, float]:
    """Параметры биномиальной решётки Кокса-Росса-Рубинштейна."""
    if n < 1 or sigma <= 0 or t <= 0:
        raise ValueError("Нужны положительные sigma, t и число шагов")

    dt = t / n
    u = float(np.exp(sigma * np.sqrt(dt)))
    d = float(1.0 / u)
    growth = float(np.exp(r * dt))
    p = float((growth - d) / (u - d))

    if not (0.0 < p < 1.0):
        raise ValueError(f"Риск-нейтральная вероятность вне диапазона: p={p}")
    if not (d < growth < u):
        raise ValueError("Нарушено условие без арбитража: d < R < u")

    return {
        "dt": float(dt),
        "u": u,
        "d": d,
        "R": growth,
        "p": p,
    }


def payoff(price: float, strike: float, option_type: str) -> float:
    """Выплата по опциону колл или пут."""
    if option_type == "call":
        return max(price - strike, 0.0)
    if option_type == "put":
        return max(strike - price, 0.0)
    raise ValueError(f"Неизвестный тип опциона: {option_type}")


def build_lattices(
    s0: float,
    strike: float,
    params: dict[str, float],
    n: int,
    option_type: str,
    american: bool,
) -> tuple[list[list[float]], list[list[float]], float]:
    """Строит решётку цен и решётку стоимости опциона."""
    u, d, growth, p = params["u"], params["d"], params["R"], params["p"]

    prices = [[0.0] * (step + 1) for step in range(n + 1)]
    for step in range(n + 1):
        for j in range(step + 1):
            prices[step][j] = s0 * (u**j) * (d ** (step - j))

    values = [[0.0] * (step + 1) for step in range(n + 1)]
    for j in range(n + 1):
        values[n][j] = payoff(prices[n][j], strike, option_type)

    for step in range(n - 1, -1, -1):
        for j in range(step + 1):
            continuation = (
                p * values[step + 1][j + 1] + (1.0 - p) * values[step + 1][j]
            ) / growth
            if american:
                values[step][j] = max(
                    continuation, payoff(prices[step][j], strike, option_type)
                )
            else:
                values[step][j] = continuation

    return prices, values, float(values[0][0])


def price_with_recursion(
    s0: float,
    strike: float,
    params: dict[str, float],
    n: int,
    option_type: str,
    american: bool,
) -> float:
    """Считает только цену опциона, без хранения всей решётки."""
    u, d, growth, p = params["u"], params["d"], params["R"], params["p"]
    values = np.array(
        [payoff(s0 * (u**j) * (d ** (n - j)), strike, option_type) for j in range(n + 1)],
        dtype=float,
    )

    for step in range(n - 1, -1, -1):
        next_values = values
        values = np.empty(step + 1, dtype=float)
        for j in range(step + 1):
            continuation = (
                p * next_values[j + 1] + (1.0 - p) * next_values[j]
            ) / growth
            if american:
                price = s0 * (u**j) * (d ** (step - j))
                values[j] = max(continuation, payoff(price, strike, option_type))
            else:
                values[j] = continuation

    return float(values[0])


def black_scholes(
    s0: float,
    strike: float,
    r: float,
    t: float,
    sigma: float,
    option_type: str,
) -> float:
    """Цена европейского опциона по формуле Блэка-Шоулза."""
    d1 = (np.log(s0 / strike) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if option_type == "call":
        return float(s0 * norm.cdf(d1) - strike * np.exp(-r * t) * norm.cdf(d2))
    if option_type == "put":
        return float(strike * np.exp(-r * t) * norm.cdf(-d2) - s0 * norm.cdf(-d1))
    raise ValueError(f"Неизвестный тип опциона: {option_type}")


def save_lattice_csv(path: Path, lattice: list[list[float]]) -> None:
    """Сохраняет треугольную решётку в CSV."""
    rows = []
    for step, row_values in enumerate(lattice):
        row: dict[str, object] = {"step": step}
        for j, value in enumerate(row_values):
            row[f"up_{j}"] = value
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8f")


def _plot_convergence(asset_results: dict[str, object], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, ticker in zip(axes, ASSETS):
        item = asset_results[ticker]
        steps = [row["N"] for row in item["convergence"]]
        euro_calls = [row["european_call"] for row in item["convergence"]]
        euro_puts = [row["european_put"] for row in item["convergence"]]
        bs_call = item["black_scholes"]["call"]
        bs_put = item["black_scholes"]["put"]

        ax.plot(steps, euro_calls, marker="o", label="Биномиальный колл")
        ax.axhline(bs_call, color="#1f77b4", linestyle="--", label="Блэк-Шоулз: колл")
        ax.plot(steps, euro_puts, marker="s", label="Биномиальный пут")
        ax.axhline(bs_put, color="#ff7f0e", linestyle="--", label="Блэк-Шоулз: пут")
        ax.set_xscale("log")
        ax.set_title(f"{ticker}: цены европейских опционов")
        ax.set_xlabel("Число шагов")
        ax.set_ylabel("Цена опциона")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Сходимость цен европейских опционов к формуле Блэка-Шоулза", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _build_tables(results: dict[str, object]) -> dict[str, pd.DataFrame]:
    overview_rows = []
    option_rows = []
    american_rows = []

    for ticker in ASSETS:
        item = results["assets"][ticker]
        overview_rows.append(
            {
                "Акция": ticker,
                "Наблюдений": item["return_count"],
                "S0": round(item["s0"], 4),
                "a (день)": f"{item['a']:.6f}",
                "σ (день)": f"{item['sigma_daily']:.6f}",
                "σ (год)": f"{item['sigma_annual']:.6f}",
                "p Шапиро": f"{item['shapiro_p']:.4f}",
            }
        )
        for row in item["convergence"]:
            option_rows.append(
                {
                    "Акция": ticker,
                    "N": row["N"],
                    "Колл": f"{row['european_call']:.4f}",
                    "Пут": f"{row['european_put']:.4f}",
                    "Колл B-Sh": f"{item['black_scholes']['call']:.4f}",
                    "Пут B-Sh": f"{item['black_scholes']['put']:.4f}",
                    "Паритет": f"{row['parity_error']:.2e}",
                }
            )
            american_rows.append(
                {
                    "Акция": ticker,
                    "N": row["N"],
                    "Амер. колл": f"{row['american_call']:.4f}",
                    "Амер. пут": f"{row['american_put']:.4f}",
                    "Европ. колл": f"{row['european_call']:.4f}",
                    "Европ. пут": f"{row['european_put']:.4f}",
                    "Премия колл": f"{row['american_call'] - row['european_call']:.4f}",
                    "Премия пут": f"{row['american_put'] - row['european_put']:.4f}",
                }
            )

    return {
        "overview": pd.DataFrame(overview_rows),
        "european": pd.DataFrame(option_rows),
        "american": pd.DataFrame(american_rows),
    }


def run_analysis(verbose: bool = True) -> dict[str, object]:
    """Выполняет весь расчёт и сохраняет результаты."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    asset_results: dict[str, object] = {}
    json_assets: dict[str, object] = {}

    for ticker in ASSETS:
        asset = load_asset(ticker)
        s0 = asset["s0"]
        strike = s0
        sigma = asset["sigma_annual"]
        r = RISK_FREE_RATE
        t = MATURITY

        small_params = crr_parameters(s0, sigma, r, t, LATTICE_STEPS)
        price_lattice, euro_call_lattice, euro_call = build_lattices(
            s0, strike, small_params, LATTICE_STEPS, "call", False
        )
        _, euro_put_lattice, euro_put = build_lattices(
            s0, strike, small_params, LATTICE_STEPS, "put", False
        )
        _, american_call_lattice, american_call = build_lattices(
            s0, strike, small_params, LATTICE_STEPS, "call", True
        )
        _, american_put_lattice, american_put = build_lattices(
            s0, strike, small_params, LATTICE_STEPS, "put", True
        )

        lattice_names = {
            "stock": price_lattice,
            "european_call": euro_call_lattice,
            "european_put": euro_put_lattice,
            "american_call": american_call_lattice,
            "american_put": american_put_lattice,
        }
        lattice_files: dict[str, str] = {}
        for name, lattice in lattice_names.items():
            filename = f"{ticker}_{name}_lattice.csv"
            save_lattice_csv(RESULTS_DIR / filename, lattice)
            lattice_files[name] = f"results/{filename}"

        convergence = []
        for n in STEP_COUNTS:
            params = crr_parameters(s0, sigma, r, t, n)
            european_call_price = price_with_recursion(
                s0, strike, params, n, "call", False
            )
            european_put_price = price_with_recursion(
                s0, strike, params, n, "put", False
            )
            american_call_price = price_with_recursion(
                s0, strike, params, n, "call", True
            )
            american_put_price = price_with_recursion(
                s0, strike, params, n, "put", True
            )
            parity_error = (
                european_call_price
                - european_put_price
                - (s0 - strike * np.exp(-r * t))
            )
            convergence.append(
                {
                    "N": int(n),
                    "european_call": european_call_price,
                    "european_put": european_put_price,
                    "american_call": american_call_price,
                    "american_put": american_put_price,
                    "parity_error": float(parity_error),
                    "u": params["u"],
                    "d": params["d"],
                    "R": params["R"],
                    "p": params["p"],
                }
            )

        bs_call = black_scholes(s0, strike, r, t, sigma, "call")
        bs_put = black_scholes(s0, strike, r, t, sigma, "put")

        asset_results[ticker] = {
            **asset,
            "strike": strike,
            "small_params": small_params,
            "lattices": lattice_names,
            "lattice_files": lattice_files,
            "small_step_prices": {
                "european_call": euro_call,
                "european_put": euro_put,
                "american_call": american_call,
                "american_put": american_put,
            },
            "convergence": convergence,
            "black_scholes": {"call": bs_call, "put": bs_put},
        }

        json_assets[ticker] = {
            key: value
            for key, value in asset_results[ticker].items()
            if key not in {"prices", "returns", "lattices"}
        }

    report = {
        "settings": {
            "risk_free_rate": r,
            "maturity_years": t,
            "strike_rule": "K = S0",
            "trading_days": TRADING_DAYS,
            "maximum_calendar_gap_days_for_one_return": MAX_GAP_DAYS,
            "lattice_steps": LATTICE_STEPS,
            "step_counts": list(STEP_COUNTS),
            "data_source": "DAF/data/PLZL.csv, DAF/data/SNGS.csv",
        },
        "assets": json_assets,
    }

    results_json = RESULTS_DIR / "lab5_results.json"
    results_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    convergence_plot = RESULTS_DIR / "lab5_convergence.png"
    _plot_convergence(asset_results, convergence_plot)

    tables = _build_tables(report)

    if verbose:
        print("ЛАБОРАТОРНАЯ РАБОТА 5: ОПЦИОНЫ")
        print(
            f"Данные: PLZL, SNGS. Лог-доходности. r={r:.0%}, T={t} года, K=S0."
        )
        print("\nПараметры распределений:")
        print(tables["overview"].to_string(index=False))
        print("\nЕвропейские опционы, сходимость и паритет:")
        print(tables["european"].to_string(index=False))
        print("\nАмериканские опционы:")
        print(tables["american"].to_string(index=False))
        print(f"\nJSON: {results_json}")
        print(f"График: {convergence_plot}")

    return {
        "report": report,
        "assets": asset_results,
        "tables": tables,
        "results_json": results_json,
        "convergence_plot": convergence_plot,
    }


if __name__ == "__main__":
    run_analysis()
