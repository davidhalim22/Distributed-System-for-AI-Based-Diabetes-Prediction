"""Helpers for the gene labels used as feature names (shared by AI and Computational Biology).

Some feature names combine several genes, e.g. 'MEIS3///MEIS3P1' or
'ABCC13///ABCC13'. These helpers decide which labels map to exactly one gene.
"""

SEPARATOR = "///"


def symbols_in(label):
    """Distinct gene symbols inside one feature label, in order of appearance."""
    symbols = []
    for part in str(label).split(SEPARATOR):
        part = part.strip()
        if part and part not in symbols:
            symbols.append(part)
    return symbols


def single_symbol(label):
    """Return the gene symbol if the label maps to exactly one gene, else None."""
    symbols = symbols_in(label)
    return symbols[0] if len(symbols) == 1 else None