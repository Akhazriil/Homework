from pathlib import Path

import nbformat as nbf


path = Path(__file__).with_name("lab5_options.ipynb")
nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python (nlp_pos)",
        "language": "python",
        "name": "nlp_pos",
    },
    "language_info": {"name": "python", "version": "3.12"},
}

nb["cells"] = [
    nbf.v4.new_markdown_cell(
        "# Лабораторная работа 5. Опционы\n\n"
        "Данные: PLZL и SNGS из `../data/`. Логарифмические доходности,\n"
        "биномиальная модель Кокса–Росса–Рубинштейна и модель Блэка–Шоулза.\n\n"
        "Параметры: $r=5\\%$ годовых, $T=0{,}5$ года, $K=S_0$."
    ),
    nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "import sys\n\n"
        "sys.path.insert(0, str(Path.cwd()))\n"
        "from lab5_options import run_analysis\n"
        "from IPython.display import HTML, Image, display\n\n"
        "results = run_analysis(verbose=False)\n"
        "style = (\n"
        "    '<style>'\n"
        "    '.lab {border-collapse:collapse;width:100%;font-size:12px;}'\n"
        "    '.lab th,.lab td {border-bottom:1px solid #ccd3df;padding:5px;text-align:center;}'\n"
        "    '.lab th {background:#eaf0f8;}'\n"
        "    '</style>'\n"
        ")\n"
        "for title, table in results['tables'].items():\n"
        "    display(HTML(style + f'<h3>{title}</h3>' + table.to_html(index=False, border=0, classes='lab')))\n"
        "display(Image(filename=str(results['convergence_plot']), width=1000))"
    ),
]

nbf.write(nb, path)
nbf.validate(nbf.read(path, as_version=4))
print(f"Notebook created: {path}")
