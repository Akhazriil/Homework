"""Лабораторная работа 4: VaR, ES и бутстреп-оценка VaR.

Скрипт работает только с локальными CSV-файлами из папки data и не обращается
к yfinance или другим сетевым сервисам.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, shapiro


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

ASSETS = ("SNGS", "T")
PRICE_COUNT = 400
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 42
MAX_DAILY_GAP_DAYS = 4


def load_asset_data(
    ticker: str, price_count: int = PRICE_COUNT
) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Загружает цены из локального CSV и возвращает цены и лог-доходности."""
    if ticker not in ASSETS:
        raise ValueError(f"Неизвестная акция: {ticker}")

    path = DATA_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл с данными: {path}")

    prices = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "close"}.issubset(prices.columns):
        raise ValueError(f"В {path.name} должны быть столбцы date и close")

    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = (
        prices.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
    )
    prices = prices.loc[prices["close"] > 0].copy()

    prices = prices.tail(price_count).copy().reset_index(drop=True)
    prices["log_return"] = np.log(prices["close"] / prices["close"].shift(1))
    gap_days = prices["date"].diff().dt.days
    long_gap = gap_days > MAX_DAILY_GAP_DAYS
    excluded_long_gaps = int(long_gap.sum())
    # Не считаем многодневный пропуск обычной однодневной доходностью.
    prices.loc[long_gap, "log_return"] = np.nan
    returns = prices["log_return"].dropna().to_numpy(dtype=float)

    if len(returns) < 252:
        raise ValueError(
            f"Для {ticker} получено только {len(returns)} доходностей; требуется не менее 252"
        )
    if not np.isfinite(returns).all():
        raise ValueError(f"В доходностях {ticker} обнаружены бесконечные или неопределённые значения")

    return prices, returns, excluded_long_gaps


def calculate_var_es(
    returns: np.ndarray, confidence_level: float = CONFIDENCE_LEVEL
) -> dict[str, float | int]:
    """Считает исторические и нормальные VaR и ES для нижнего хвоста доходностей."""
    values = np.asarray(returns, dtype=float)
    alpha = 1.0 - confidence_level
    if not 0.0 < alpha < 0.5:
        raise ValueError("Уровень доверия должен задавать нижний хвост между 0 и 50%")

    mu = float(values.mean())
    sigma = float(values.std(ddof=1))
    z_alpha = float(norm.ppf(alpha))

    var_hist = float(np.quantile(values, alpha))
    tail_values = values[values <= var_hist]
    es_hist = float(tail_values.mean())

    var_normal = mu + z_alpha * sigma
    es_normal = mu - sigma * float(norm.pdf(z_alpha)) / alpha

    return {
        "alpha": alpha,
        "mean": mu,
        "std": sigma,
        "var_historical": var_hist,
        "es_historical": es_hist,
        "historical_tail_count": int(len(tail_values)),
        "var_normal": float(var_normal),
        "es_normal": float(es_normal),
    }


def bootstrap_var(
    returns: np.ndarray,
    estimates: dict[str, float | int],
    confidence_level: float = CONFIDENCE_LEVEL,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, object]]:
    """Оценивает точность двух оценок VaR повторной выборкой с возвращением.

    Для каждой бутстреп-выборки отдельно рассчитываются исторический VaR
    и VaR нормальной модели. Для обеих оценок строятся процентильный
    и нормальный доверительные интервалы.
    """
    values = np.asarray(returns, dtype=float)
    alpha = 1.0 - confidence_level
    z_alpha = float(norm.ppf(alpha))
    z_interval = float(norm.ppf(0.5 + confidence_level / 2.0))
    rng = np.random.default_rng(seed)

    samples = rng.choice(values, size=(replicates, len(values)), replace=True)
    historical_values = np.quantile(samples, alpha, axis=1)
    normal_values = samples.mean(axis=1) + z_alpha * samples.std(axis=1, ddof=1)

    distributions = {
        "historical": (historical_values, float(estimates["var_historical"])),
        "normal": (normal_values, float(estimates["var_normal"])),
    }
    tail_probability = (1.0 - confidence_level) / 2.0
    result: dict[str, dict[str, object]] = {}

    for method, (bootstrap_estimates, point_estimate) in distributions.items():
        standard_error = float(np.std(bootstrap_estimates, ddof=1))
        percentile_ci = np.quantile(
            bootstrap_estimates,
            [tail_probability, 1.0 - tail_probability],
        )
        normal_ci = (
            point_estimate - z_interval * standard_error,
            point_estimate + z_interval * standard_error,
        )

        result[method] = {
            "point_estimate": point_estimate,
            "bootstrap_std": standard_error,
            "percentile_ci": [float(percentile_ci[0]), float(percentile_ci[1])],
            "normal_ci": [float(normal_ci[0]), float(normal_ci[1])],
            "bootstrap_values": bootstrap_estimates,
        }

    return result


def _format_percent(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _plot_returns(asset_results: dict[str, dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, ticker in zip(axes, ASSETS):
        item = asset_results[ticker]
        returns = np.asarray(item["returns"]) * 100.0
        estimates = item["estimates"]

        ax.hist(
            returns,
            bins=35,
            density=True,
            color="#80b1d3",
            edgecolor="white",
            alpha=0.85,
            label="Фактические доходности",
        )
        x = np.linspace(returns.min() - 0.5, returns.max() + 0.5, 400)
        ax.plot(
            x,
            norm.pdf(x, loc=estimates["mean"] * 100, scale=estimates["std"] * 100),
            color="#d62728",
            linewidth=2,
            label="Теоретическая кривая",
        )
        ax.axvline(
            estimates["var_historical"] * 100,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.8,
            label="VaR по истории",
        )
        ax.axvline(
            estimates["var_normal"] * 100,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.8,
            label="VaR по формуле",
        )
        ax.axvline(
            estimates["es_historical"] * 100,
            color="#8c2d04",
            linestyle=":",
            linewidth=1.8,
            label="ES по истории",
        )
        ax.axvline(
            estimates["es_normal"] * 100,
            color="#984ea3",
            linestyle=":",
            linewidth=1.8,
            label="ES по формуле",
        )
        ax.set_title(f"Акция {ticker}: как часто бывали разные доходности")
        ax.set_xlabel("Доходность за день, %")
        ax.set_ylabel("Плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Доходности акций и границы возможных убытков (95%)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_bootstrap(asset_results: dict[str, dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    method_names = {
        "historical": "вариант по истории",
        "normal": "вариант по формуле",
    }

    for row, ticker in enumerate(ASSETS):
        item = asset_results[ticker]
        for col, method in enumerate(("historical", "normal")):
            ax = axes[row, col]
            bootstrap_result = item["bootstrap"][method]
            boot_values = np.asarray(bootstrap_result["bootstrap_values"]) * 100.0
            percentile_ci = np.asarray(bootstrap_result["percentile_ci"]) * 100.0
            normal_ci = np.asarray(bootstrap_result["normal_ci"]) * 100.0
            point = float(bootstrap_result["point_estimate"]) * 100.0

            ax.hist(
                boot_values,
                bins=40,
                color="#b3cde3",
                edgecolor="white",
                alpha=0.9,
                label="Ответы по пробным выборкам",
            )
            ax.axvspan(
                percentile_ci[0],
                percentile_ci[1],
                color="#1f77b4",
                alpha=0.18,
                label="Интервал по порядку",
            )
            ax.axvspan(
                normal_ci[0],
                normal_ci[1],
                color="#ff7f0e",
                alpha=0.18,
                label="Интервал по разбросу",
            )
            ax.axvline(point, color="#202020", linewidth=1.8, label="Ответ по всем данным")
            ax.set_title(f"{ticker}: VaR, {method_names[method]}")
            ax.set_xlabel("VaR, %")
            ax.set_ylabel("Сколько раз получился такой ответ")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("Как менялся расчёт VaR на пробных выборках", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_analysis(verbose: bool = True) -> dict[str, object]:
    """Выполняет расчёт, сохраняет результаты и графики, возвращает таблицы."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    asset_results: dict[str, dict[str, object]] = {}
    json_assets: dict[str, dict[str, object]] = {}
    var_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []

    for asset_index, ticker in enumerate(ASSETS):
        prices, returns, excluded_long_gaps = load_asset_data(ticker)
        estimates = calculate_var_es(returns)
        normality_stat, normality_p = shapiro(returns)
        asset_seed = BOOTSTRAP_SEED + asset_index
        bootstrap = bootstrap_var(
            returns,
            estimates,
            replicates=BOOTSTRAP_REPLICATES,
            seed=asset_seed,
        )

        adjustment: dict[str, object] | None = None
        if ticker == "T":
            adjustment = {
                "type": "скорректированная цена закрытия (Adj Close)",
                "source": "Yahoo Finance, тикер T (AT&T)",
                "description": "В локальном CSV сохранены скорректированные цены закрытия; сетевое обращение при расчёте не требуется.",
            }

        date_start = prices["date"].iloc[0].date().isoformat()
        date_end = prices["date"].iloc[-1].date().isoformat()
        asset_results[ticker] = {
            "prices": prices,
            "returns": returns,
            "estimates": estimates,
            "normality": {
                "statistic": float(normality_stat),
                "p_value": float(normality_p),
                "not_rejected_at_5_percent": bool(normality_p > 0.05),
            },
            "bootstrap": bootstrap,
            "price_count": int(len(prices)),
            "return_count": int(len(returns)),
            "excluded_long_gap_returns": excluded_long_gaps,
            "date_start": date_start,
            "date_end": date_end,
            "adjustment": adjustment,
            "bootstrap_seed": asset_seed,
        }

        var_rows.append(
            {
                "Акция": ticker,
                "Число цен": int(len(prices)),
                "Число доходностей": int(len(returns)),
                "p-value Шапиро": (
                    f"{normality_p:.4f}"
                    if normality_p >= 0.0001
                    else f"{normality_p:.2e}"
                ),
                "VaR ист.": _format_percent(estimates["var_historical"]),
                "ES ист.": _format_percent(estimates["es_historical"]),
                "VaR норм.": _format_percent(estimates["var_normal"]),
                "ES норм.": _format_percent(estimates["es_normal"]),
            }
        )

        for method, method_label in (
            ("historical", "Исторический"),
            ("normal", "Нормальная модель"),
        ):
            result = bootstrap[method]
            bootstrap_rows.append(
                {
                    "Акция": ticker,
                    "VaR": method_label,
                    "Оценка": _format_percent(result["point_estimate"]),
                    "Ст. отклонение, п.п.": f"{100 * result['bootstrap_std']:.3f}",
                    "95% ДИ, процентильный": "["
                    + _format_percent(result["percentile_ci"][0])
                    + "; "
                    + _format_percent(result["percentile_ci"][1])
                    + "]",
                    "95% ДИ, нормальный": "["
                    + _format_percent(result["normal_ci"][0])
                    + "; "
                    + _format_percent(result["normal_ci"][1])
                    + "]",
                }
            )

        json_assets[ticker] = {
            "price_count": int(len(prices)),
            "return_count": int(len(returns)),
            "excluded_long_gap_returns": excluded_long_gaps,
            "date_start": date_start,
            "date_end": date_end,
            "adjustment": adjustment,
            "normality": asset_results[ticker]["normality"],
            "estimates": estimates,
            "bootstrap": {
                method: {
                    key: value
                    for key, value in bootstrap[method].items()
                    if key != "bootstrap_values"
                }
                for method in ("historical", "normal")
            },
            "bootstrap_seed": asset_seed,
        }

    returns_plot = RESULTS_DIR / "lab4_returns.png"
    bootstrap_plot = RESULTS_DIR / "lab4_bootstrap.png"
    _plot_returns(asset_results, returns_plot)
    _plot_bootstrap(asset_results, bootstrap_plot)

    report_data = {
        "settings": {
            "confidence_level": CONFIDENCE_LEVEL,
            "tail_probability": 1.0 - CONFIDENCE_LEVEL,
            "price_count_requested": PRICE_COUNT,
            "maximum_calendar_gap_days_for_one_return": MAX_DAILY_GAP_DAYS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed_base": BOOTSTRAP_SEED,
            "return_type": "logarithmic",
            "data_source": "локальные CSV-файлы data/SNGS.csv и data/T.csv; для T сохранён Yahoo Finance Adj Close",
        },
        "assets": json_assets,
        "figures": {
            "returns": str(returns_plot.relative_to(BASE_DIR)),
            "bootstrap": str(bootstrap_plot.relative_to(BASE_DIR)),
        },
    }
    results_json = RESULTS_DIR / "lab4_fin_results.json"
    results_json.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    var_table = pd.DataFrame(var_rows)
    bootstrap_table = pd.DataFrame(bootstrap_rows)

    if verbose:
        print("ЛАБОРАТОРНАЯ РАБОТА 4: VaR, ES И БУТСТРЕП")
        print("Источник данных: локальные CSV; сетевые запросы не выполняются.")
        print(
            f"Доходности: логарифмические; доверие: {CONFIDENCE_LEVEL:.0%}; "
            f"бутстреп-повторов: {BOOTSTRAP_REPLICATES:,}; seed: 42 для SNGS и 43 для T."
        )
        print("VaR и ES показаны как нижние квантили доходности, поэтому значения отрицательные.")
        print("\nДанные, проверка нормальности, VaR и ES:")
        print(var_table.to_string(index=False))
        print("\nБутстреп VaR (стандартное отклонение выражено в процентных пунктах):")
        print(bootstrap_table.to_string(index=False))
        print(f"\nРезультаты сохранены: {results_json}")
        print(f"Графики сохранены: {returns_plot}, {bootstrap_plot}")

    return {
        "report_data": report_data,
        "assets": asset_results,
        "var_table": var_table,
        "bootstrap_table": bootstrap_table,
        "results_json": results_json,
        "returns_plot": returns_plot,
        "bootstrap_plot": bootstrap_plot,
    }


if __name__ == "__main__":
    run_analysis()
