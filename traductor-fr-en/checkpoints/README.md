# checkpoints/ — dónde montar el modelo entrenado

Copia aquí el modelo. Los scripts lo buscan automáticamente en esta carpeta
(`traductor_fr_en.pt` → `traductor_fr_en/` → cualquier otro `*.pt` → cualquier carpeta con `data.pkl`).

## Opción A — un único archivo

```
checkpoints/
└── traductor_fr_en.pt
```

## Opción B — la carpeta del modelo (varios archivos)

Un `.pt` de PyTorch es un zip; si lo descomprimes (o lo descargaste ya descomprimido) queda así.
Copia la carpeta completa **sin renombrar nada de lo que hay dentro**:

```
checkpoints/
└── traductor_fr_en/          # el nombre de la carpeta da igual
    ├── data.pkl
    ├── byteorder
    ├── version
    └── data/
        ├── 0
        ├── 1
        └── …                 # un archivo por tensor
```

Si al copiarla quedó una carpeta dentro de otra (`traductor_fr_en/traductor_fr_en/data.pkl`)
también funciona: se busca `data.pkl` recursivamente.

Si prefieres tener un solo archivo:

```bash
python scripts/pack_checkpoint.py checkpoints/traductor_fr_en -o checkpoints/traductor_fr_en.pt
```

## Verificar que se montó bien

```bash
python scripts/translate.py --show-config
```

Debe imprimir la configuración guardada en el checkpoint. Si se entrenó con el notebook original
y `data/raw/eng-fra.txt`, espera:

```
d_model 256 · n_heads 8 · d_ff 512 · num_layers 3 · dropout 0.1 · max_len 32
input_vocab_size 19035 · output_vocab_size 11668 · parámetros 14,813,332
```

Para apuntar a otra ruta: `python scripts/translate.py -c ruta/al/modelo "Bonjour"`.

> Los pesos no se suben a git (ver `.gitignore`).
