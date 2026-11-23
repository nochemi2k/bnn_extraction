# JCIM Overleaf submission package

The package contains two independently compilable documents:

- `main/main.tex`: main manuscript, its cited bibliography, and five main figures.
- `si/si.tex`: Supporting Information and ten SI figures; no separate bibliography is required.

For separate Overleaf projects, upload the contents of `main/` and `si/` respectively and compile `main.tex` or `si.tex`. For one Overleaf project containing both documents, upload the full package and select the desired root document.

The main document uses the ACS `chem-acs` bibliography style through `biblatex`; compile with biber enabled (the Overleaf default). Only referenced PDF figures are included. Compiled PDFs and local build caches are intentionally excluded from the upload package.
