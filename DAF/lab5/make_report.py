"""Собирает LaTeX-отчёт по данным, сохранённым lab5_options.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
REPORT_PATH = BASE_DIR / "lab5_report.tex"


def f(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def sci(value: float) -> str:
    return f"{value:.1e}".replace(".", "{,}")


def lattice_rows(path: Path, digits: int = 2) -> str:
    frame = pd.read_csv(path)
    lines = []
    for _, row in frame.iterrows():
        cells = [str(int(row["step"]))]
        for column in frame.columns[1:]:
            value = row[column]
            cells.append("---" if pd.isna(value) else f(float(value), digits))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def lattice_tables(items: dict[str, object], entries: list[tuple[str, str, int]]) -> str:
    blocks = []
    for ticker, item in items.items():
        parts = [f"\\subsection{{{ticker}}}"]
        for title, key, digits in entries:
            filename = Path(item["lattice_files"][key]).name
            parts.append(
                f"""
\\begin{{table}}[H]
\\centering
\\caption{{{ticker}: {title}}}
\\footnotesize
\\begin{{tabular}}{{@{{}}c c c c c c@{{}}}}
\\toprule
Шаг & Вверх 0 & Вверх 1 & Вверх 2 & Вверх 3 & Вверх 4 \\\\
\\midrule
{lattice_rows(RESULTS_DIR / filename, digits)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
            )
        blocks.append("\n".join(parts))
    return "\n".join(blocks)


def main() -> None:
    results = json.loads((RESULTS_DIR / "lab5_results.json").read_text(encoding="utf-8"))
    settings = results["settings"]
    assets = results["assets"]
    r_pct = int(settings["risk_free_rate"] * 100)
    t_years = f"{settings['maturity_years']:g}".replace(".", "{,}")
    gap_days = settings["maximum_calendar_gap_days_for_one_return"]

    overview_rows = []
    bs_rows = []
    convergence_rows = []
    parity_rows = []
    american_rows = []

    for ticker, item in assets.items():
        overview_rows.append(
            " & ".join(
                [
                    ticker,
                    str(item["return_count"]),
                    f(item["s0"], 2),
                    f(item["strike"], 2),
                    f(item["a"], 6),
                    f(item["sigma_daily"], 6),
                    f(item["sigma_annual"], 6),
                    f(item["shapiro_p"], 4),
                ]
            )
            + r" \\"
        )
        bs_rows.append(
            " & ".join(
                [
                    ticker,
                    f(item["black_scholes"]["call"], 4),
                    f(item["black_scholes"]["put"], 4),
                ]
            )
            + r" \\"
        )
        for row in item["convergence"]:
            convergence_rows.append(
                " & ".join(
                    [
                        ticker,
                        str(row["N"]),
                        f(row["european_call"], 4),
                        f(row["european_put"], 4),
                        f(item["black_scholes"]["call"], 4),
                        f(item["black_scholes"]["put"], 4),
                    ]
                )
                + r" \\"
            )
            if row["N"] in (4, 100, 1000):
                parity_rows.append(
                    " & ".join(
                        [
                            ticker,
                            str(row["N"]),
                            f(row["european_call"], 4),
                            f(row["european_put"], 4),
                            sci(abs(row["parity_error"])),
                        ]
                    )
                    + r" \\"
                )
            if row["N"] in (4, 10, 100, 1000):
                american_rows.append(
                    " & ".join(
                        [
                            ticker,
                            str(row["N"]),
                            f(row["american_call"], 4),
                            f(row["european_call"], 4),
                            f(row["american_put"], 4),
                            f(row["european_put"], 4),
                            f(row["american_put"] - row["european_put"], 4),
                        ]
                    )
                    + r" \\"
                )

    overview = "\n".join(overview_rows)
    bs_table = "\n".join(bs_rows)
    convergence = "\n".join(convergence_rows)
    parity = "\n".join(parity_rows)
    american = "\n".join(american_rows)

    section1_lattices = lattice_tables(
        assets,
        [
            ("Цены акции", "stock", 2),
            ("Европейский колл", "european_call", 4),
            ("Европейский пут", "european_put", 4),
        ],
    )
    section5_lattices = lattice_tables(
        assets,
        [("Американский пут", "american_put", 4)],
    )

    tex = f"""\\documentclass[11pt,a4paper]{{article}}

\\usepackage{{fontspec}}
\\usepackage{{polyglossia}}
\\setdefaultlanguage{{russian}}
\\setmainfont{{Times New Roman}}
\\newfontfamily\\cyrillicfonttt{{Consolas}}

\\usepackage{{amsmath,amssymb}}
\\usepackage[left=2cm,right=2cm,top=2cm,bottom=2cm]{{geometry}}
\\usepackage{{graphicx}}
\\usepackage{{float}}
\\usepackage{{booktabs}}
\\usepackage{{caption}}
\\usepackage{{enumitem}}

\\setlength{{\\parindent}}{{1.25cm}}
\\renewcommand{{\\arraystretch}}{{1.15}}
\\captionsetup{{font=small,labelfont=bf}}
\\setlist[itemize]{{leftmargin=1.2cm,itemsep=0.2em,topsep=0.2em}}

\\begin{{document}}

\\begin{{center}}
{{\\Large\\bfseries Лабораторная работа № 5. Опционы в биномиальной модели}}
\\end{{center}}

Выбраны акции PLZL и SNGS. Их логарифмические доходности рассчитаны по последним 400 ценам закрытия из локальных CSV. В PLZL старые цены приведены к масштабу после изменения котировки 27.03.2025. Доходности через пропуск более {gap_days} дней не учитывались.

\\begin{{table}}[H]
\\centering
\\caption{{Исходные данные и оценки параметров}}
\\footnotesize
\\begin{{tabular}}{{@{{}}l c c c c c c c@{{}}}}
\\toprule
Акция & Число & $S_0$ & $K$ & $a$ (день) & $\\sigma$ (день) & $\\sigma$ (год) & $p$ Шапиро \\\\
\\midrule
{overview}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Принято: $r={r_pct}\\%$ годовых, $T={t_years}$ года, $K=S_0$, $\\sigma_{{\\text{{год}}}}=\\sigma_{{\\text{{день}}}}\\sqrt{{252}}$. Для явных решёток взято $N={settings['lattice_steps']}$.

\\section{{Европейские опционы в биномиальной модели}}

Логарифмическая доходность: $r_t=\\ln(P_t/P_{{t-1}})$. Параметры решётки при числе шагов $N$:
\\[
u=e^{{\\sigma\\sqrt{{T/N}}}},\\qquad d=\\frac{{1}}{{u}},\\qquad
R=e^{{rT/N}},\\qquad p=\\frac{{R-d}}{{u-d}}.
\\]
Цена акции в узле $(n,j)$:
\\[
S_n(j)=S_0u^jd^{{n-j}},\\qquad j=0,1,\\ldots,n.
\\]
Выплаты по опционам:
\\[
f_N=\\max(0,S_N-K),\\qquad g_N=\\max(0,K-S_N).
\\]
Цена европейского опциона находится обратным проходом:
\\[
V_n(j)=\\frac{{pV_{{n+1}}(j+1)+(1-p)V_{{n+1}}(j)}}{{R}},\\qquad n=N-1,\\ldots,0.
\\]
Для колла $V_N=f_N$, для пута $V_N=g_N$.

При $N=4$ цены опционов в начальном узле: PLZL --- колл {f(assets['PLZL']['small_step_prices']['european_call'], 4)}, пут {f(assets['PLZL']['small_step_prices']['european_put'], 4)}; SNGS --- колл {f(assets['SNGS']['small_step_prices']['european_call'], 4)}, пут {f(assets['SNGS']['small_step_prices']['european_put'], 4)}.

\\subsection{{Решётки при $N=4$}}
{section1_lattices}

\\section{{Модель Блэка--Шоулза}}

Для европейских опционов без дивидендов:
\\[
d_1=\\frac{{\\ln(S_0/K)+(r+\\sigma^2/2)T}}{{\\sigma\\sqrt{{T}}}},
\\qquad d_2=d_1-\\sigma\\sqrt{{T}},
\\]
\\[
C=S_0\\Phi(d_1)-Ke^{{-rT}}\\Phi(d_2),\\qquad
P=Ke^{{-rT}}\\Phi(-d_2)-S_0\\Phi(-d_1).
\\]

\\begin{{table}}[H]
\\centering
\\caption{{Цены по формуле Блэка--Шоулза}}
\\begin{{tabular}}{{@{{}}l c c@{{}}}}
\\toprule
Акция & Колл & Пут \\\\
\\midrule
{bs_table}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\section{{Увеличение числа шагов}}

Число шагов увеличивалось от $N=4$ до $N=1000$. При каждом $N$ пересчитывались $u,d,R,p$ и цена опциона обратным проходом.

\\begin{{table}}[H]
\\centering
\\caption{{Цены европейских опционов при разном числе шагов}}
\\footnotesize
\\begin{{tabular}}{{@{{}}l c c c c c@{{}}}}
\\toprule
Акция & $N$ & Колл & Пут & Колл Б--Ш & Пут Б--Ш \\\\
\\midrule
{convergence}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=\\textwidth]{{results/lab5_convergence.png}}
\\caption{{Сходимость цен европейских опционов к формуле Блэка--Шоулза}}
\\end{{figure}}

Вывод: с увеличением числа шагов биномиальные цены приближаются к ценам Блэка--Шоулза. При $N=1000$ расхождение для PLZL составляет менее 0,06, для SNGS --- менее 0,001.

\\section{{Паритет опционов колл и пут}}

Для европейских опционов без дивидендов выполняется:
\\[
C-P=S_0-Ke^{{-rT}}.
\\]
Проверка в биномиальной модели:
\\[
\\Delta=C_{{bin}}-P_{{bin}}-\\left(S_0-Ke^{{-rT}}\\right).
\\]

\\begin{{table}}[H]
\\centering
\\caption{{Проверка паритета}}
\\begin{{tabular}}{{@{{}}l c c c c@{{}}}}
\\toprule
Акция & $N$ & Колл & Пут & $|\\Delta|$ \\\\
\\midrule
{parity}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Вывод: значения $\\Delta$ имеют порядок $10^{{-11}}$ и меньше, поэтому паритет выполняется с точностью до ошибок округления.

\\section{{Американские опционы в биномиальной модели}}

Американский опцион можно исполнить досрочно. На каждом узле сравниваются продолжение и немедленное исполнение:
\\[
V_n(j)=\\max\\left\\{{
\\frac{{pV_{{n+1}}(j+1)+(1-p)V_{{n+1}}(j)}}{{R}},\\,
\\max(0,S_n(j)-K)
\\right\\}}
\\]
для колла и
\\[
V_n(j)=\\max\\left\\{{
\\frac{{pV_{{n+1}}(j+1)+(1-p)V_{{n+1}}(j)}}{{R}},\\,
\\max(0,K-S_n(j))
\\right\\}}
\\]
для пута.

\\begin{{table}}[H]
\\centering
\\caption{{Американские и европейские цены}}
\\footnotesize
\\begin{{tabular}}{{@{{}}l c c c c c c@{{}}}}
\\toprule
Акция & $N$ & Амер. колл & Европ. колл & Амер. пут & Европ. пут & Премия пута \\\\
\\midrule
{american}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Американский колл имеет те же значения, что и европейский колл, поэтому отдельная решётка для него не нужна. Ниже приведены решётки американского пута.

\\subsection{{Решётки американского пута при $N=4$}}
{section5_lattices}

Вывод: по бездивидентной акции досрочное исполнение колла невыгодно. Американский пут дороже европейского пута за счёт права досрочного исполнения; при $N=1000$ премия составляет {f(assets['PLZL']['convergence'][-1]['american_put'] - assets['PLZL']['convergence'][-1]['european_put'], 2)} для PLZL и {f(assets['SNGS']['convergence'][-1]['american_put'] - assets['SNGS']['convergence'][-1]['european_put'], 2)} для SNGS.

\\section{{Выводы}}

\\begin{{itemize}}
\\item Обе акции проходят проверку на нормальность логарифмических доходностей по тесту Шапиро--Уилка.
\\item Биномиальная модель даёт цены европейских опционов, сходящиеся к формуле Блэка--Шоулза при увеличении числа шагов.
\\item Паритет колл- и пут-опционов выполняется с точностью до ошибок вычислений.
\\item Американский колл совпадает с европейским коллом, а американский пут дороже европейского пута.
\\end{{itemize}}

\\end{{document}}
"""

    REPORT_PATH.write_text(tex, encoding="utf-8")
    print(f"Report source written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
