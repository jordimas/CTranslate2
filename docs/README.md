The [documentation website](https://opennmt.net/CTranslate2) is generated with [Sphinx](http://www.sphinx-doc.org).

From the repository root, build the site with Python 3.12.

```bash
./docs/update_docs.sh
```

The script installs the build dependencies in `.cache/docs-venv`. Set
`DOCS_PYTHON` to the Python executable path if `python3.12` is outside your
`PATH`. Open `docs/build/index.html` to view the site.
