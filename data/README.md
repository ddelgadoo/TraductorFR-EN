# data/

`raw/eng-fra.txt` — 135 842 pares de oraciones, una por línea: `inglés<TAB>francés`.

Solo se necesita para **reentrenar** (`scripts/train.py`) y para **evaluar** (`scripts/evaluate.py`,
que reconstruye la partición test de semilla 42). Para traducir con un checkpoint ya entrenado no se usa.

Los demás archivos de `words pairs/` (`names/*.txt`, el `.tsv` español–inglés y `data.zip`)
no los usa el notebook y no se incluyeron en el repositorio.
