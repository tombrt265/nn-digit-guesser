# nn-char-guesser

A small CNN that recognises handwritten characters (digits and letters), trained on [EMNIST balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset) (47 classes).

```
uv sync
uv run charguesser download   # fetch EMNIST into data/
uv run charguesser train      # train, saves model.pt
uv run charguesser eval       # accuracy, hardest characters, mix-ups
uv run charguesser guess      # show one random test image and the top guesses
```

EMNIST balanced merges upper/lower case for 15 letters (c, i, j, k, l, m, o, p, s, u, v, w, x, y, z), so those are predicted as the upper-case letter. `0`/`O`, `1`/`I`/`l` are inherently ambiguous.

Planned: reading handwriting from an image file. `data.preprocess` is the single place where model input is built.
