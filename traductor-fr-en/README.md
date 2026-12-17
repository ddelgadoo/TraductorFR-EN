# Traductor Transformer francés → inglés

Transformer encoder-decoder implementado desde cero en PyTorch (sin `nn.Transformer`)
que traduce **frases cortas del francés al inglés**. Este repositorio ordena el código del
notebook `Traductor.ipynb` en módulos reutilizables y deja un lugar fijo (`checkpoints/`)
para montar el modelo ya entrenado y traducir con su misma configuración.

## Estructura del repositorio

```
traductor-fr-en/
├── README.md
├── requirements.txt
├── pyproject.toml              # opcional: pip install -e .
├── checkpoints/                # ◄── AQUÍ se monta el modelo entrenado (ver checkpoints/README.md)
│   └── README.md
├── data/
│   ├── README.md
│   └── raw/eng-fra.txt         # 135 842 pares inglés<TAB>francés
├── src/traductor/
│   ├── vocab.py                # Lang (word2index/index2word) + normalize_string
│   ├── data.py                 # lectura, filtro, split 80/10/10, tensores, DataLoader
│   ├── masks.py                # máscara de padding y máscara causal
│   ├── model.py                # TokenEmbedding, MultiHeadAttention, Encoder/DecoderLayer, Transformer
│   ├── checkpoint.py           # guardar/cargar (.pt o carpeta desempaquetada)
│   ├── inference.py            # greedy_decode / traducción
│   ├── evaluate.py             # BLEU y análisis de errores por longitud
│   ├── visualize.py            # mapas de cross-attention y gráfica por longitud
│   └── train.py                # bucle de entrenamiento (con pérdida de validación)
├── scripts/                    # puntos de entrada (no requieren instalar el paquete)
│   ├── translate.py            # traducir frases / modo interactivo / archivo
│   ├── evaluate.py             # BLEU en val/test + errores por longitud
│   ├── plot_attention.py       # guarda el heatmap de cross-attention
│   ├── train.py                # reentrenar desde cero
│   └── pack_checkpoint.py      # carpeta desempaquetada → un único .pt
├── notebooks/
│   └── Traductor_original.ipynb   # notebook de Colab sin modificar
├── tests/test_smoke.py
└── outputs/                    # gráficas generadas
```

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Montar el modelo y traducir

1. Copia el modelo dentro de **`checkpoints/`**. Sirve cualquiera de las dos formas
   (detalles y verificación en [`checkpoints/README.md`](checkpoints/README.md)):
   * el archivo `traductor_fr_en.pt`, o
   * la **carpeta** del modelo (la que contiene `data.pkl`, `data/0`, `data/1`, … `version`),
     tal cual, sin renombrar sus archivos internos.
2. Comprueba que lee bien la configuración guardada en el checkpoint:

   ```bash
   python scripts/translate.py --show-config
   ```
3. Traduce:

   ```bash
   python scripts/translate.py "Bonjour, comment ça va ?"
   python scripts/translate.py --interactive
   python scripts/translate.py --file mis_frases.txt          # una frase por línea
   python scripts/translate.py -c checkpoints/otra_carpeta "Merci beaucoup !"
   ```

El modelo se **reconstruye a partir del `config` guardado dentro del checkpoint** y los
vocabularios también vienen dentro del archivo, así que para traducir no hace falta
`data/` ni ningún hiperparámetro a mano.

### Otros comandos

```bash
python scripts/evaluate.py --split test --n 500     # BLEU + errores por longitud (outputs/*.png)
python scripts/plot_attention.py "Tu veux du thé ?" "Elle aime les chats."
python scripts/train.py --epochs 10                 # reentrenar (mismos hiperparámetros del notebook)
python scripts/pack_checkpoint.py checkpoints/mi_carpeta -o checkpoints/traductor_fr_en.pt
pytest                                              # pruebas rápidas
```

### En Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/traductor-fr-en       # ajusta el nombre de tu carpeta en Drive
!pip install -q -r requirements.txt
!python scripts/translate.py "Bonjour, comment ça va ?"
```

## Arquitectura del modelo

Transformer encoder-decoder de la arquitectura de *Attention Is All You Need*, con
una diferencia: usa **pre-norm** (LayerNorm *antes* de cada subcapa) en vez de post-norm.

```
Frase FR ─► normalizar ─► ids  [SOS w1 … wn EOS PAD …]            (B, 32)
                              │
        TokenEmbedding (×√d_model) + PositionalEncoding sinusoidal  (B, 32, 256)
                              │
        ┌──────────────── Encoder × 3 ────────────────┐
        │  x = x + Dropout( SelfAttention(LN(x)) )     │  máscara: padding
        │  x = x + Dropout( FeedForward(LN(x)) )       │
        └──────────────────────────────────────────────┘
                         LayerNorm final  ─►  memory                (B, 32, 256)
                              │
Salida EN (desplazada) [SOS y1 … ] ─► TokenEmbedding + PositionalEncoding
                              │
        ┌──────────────── Decoder × 3 ────────────────┐
        │  x = x + Dropout( MaskedSelfAttn(LN(x)) )    │  máscara: padding ∧ causal
        │  x = x + Dropout( CrossAttn(LN(x), memory) ) │  Q = decoder, K,V = memory
        │  x = x + Dropout( FeedForward(LN(x)) )       │
        └──────────────────────────────────────────────┘
                         LayerNorm final
                              │
                  Linear(256 → |V_en|)  ─►  logits                  (B, n, |V_en|)
```

### Hiperparámetros (los del notebook)

| Parámetro | Valor | Dónde |
|---|---|---|
| `d_model` | 256 | tamaño de los vectores |
| `n_heads` | 8 (`d_k` = 32) | atención multi-cabeza |
| `d_ff` | 512 | capa oculta del feed-forward (Linear → ReLU → Dropout → Linear) |
| `num_layers` | 3 | capas de encoder **y** de decoder |
| `dropout` | 0.1 | residuales, feed-forward y posicional |
| `max_len` | 32 | longitud de secuencia (con SOS/EOS/PAD) y tabla posicional |
| Optimizador | Adam, `lr=3e-4` | sin warmup ni *label smoothing* |
| Épocas / batch | 10 / 64 | |
| Pérdida | `CrossEntropy(ignore_index=PAD)` | *teacher forcing*: entrada `tgt[:, :-1]`, objetivo `tgt[:, 1:]` |

### Tamaño

Con `data/raw/eng-fra.txt` y la partición del notebook (semilla 42) los vocabularios
salen de **19 035 palabras en francés** y **11 668 en inglés** (incluyen `SOS/EOS/PAD/UNK`):

| Bloque | Parámetros |
|---|---:|
| Embeddings (fr + en) | 7 859 968 |
| Encoder (3 capas + LN final) | 1 581 824 |
| Decoder (3 capas + LN final) | 2 372 864 |
| Generator `Linear(256→11668)` | 2 998 676 |
| **Total** | **14 813 332** (~59 MB en fp32) |

El total que imprime `--show-config` para tu checkpoint debería coincidir con esa cifra si
se entrenó con esos datos y esa configuración.

### Piezas

* **Tokens especiales:** `SOS=0`, `EOS=1`, `PAD=2`, `UNK=3`. Cada secuencia es
  `[SOS] ids [EOS] [PAD…]`, truncada/rellenada a `max_len`.
* **Atención:** `softmax(QKᵀ/√d_k)·V`; las posiciones no permitidas se rellenan con `-inf`.
  Máscara de *padding* `(B,1,1,n)` en el encoder y en la cross-attention; en el decoder se
  combina (`&`) con la máscara causal `(1,1,n,n)`.
* **Codificación posicional:** sinusoidal fija (buffer `pe`, no se entrena).
* **Decodificación:** *greedy* — parte de `SOS`, elige el `argmax` del último paso y se
  detiene en `EOS` o al llegar a `max_len`.

## Datos y preprocesamiento

* Fuente: `data/raw/eng-fra.txt` (inglés ⇥ francés). Se invierte para entrenar **fr → en**.
* `normalize_string`: minúsculas, **sin acentos**, conserva solo letras y `! ?`
  (el punto y los apóstrofes desaparecen: `J'ai mangé.` → `j ai mange`).
* Filtro: se descartan los pares con 15 o más palabras en cualquiera de los lados
  (131 951 de 135 842 pares se conservan).
* Partición con semilla 42: 80 % train (105 560) / 10 % val (13 195) / 10 % test (13 196).
  El vocabulario se construye **solo con train**; lo que no está ahí entra como `UNK`.

## Formato del checkpoint

```python
{
  "model_state_dict": ...,
  "config": {"d_model", "n_heads", "d_ff", "num_layers", "dropout", "max_len",
             "input_vocab_size", "output_vocab_size"},
  "input_word2index": ..., "input_index2word": ...,     # francés
  "output_word2index": ..., "output_index2word": ...,   # inglés
}
```

Se carga con `torch.load(..., weights_only=True)`: solo contiene tensores, diccionarios,
enteros y cadenas, así que no ejecuta código arbitrario.

## Limitaciones conocidas

* Vocabulario a nivel de palabra: lo desconocido es `UNK` (no hay subpalabras).
* La normalización quita acentos y puntuación; la salida está en minúsculas y sin puntos.
* Entrenado con frases cortas (menos de 15 palabras): no esperes buenos resultados con texto largo.
* Decodificación *greedy* (sin *beam search*).

## Cambios respecto al notebook

* Código separado en módulos; el modelo conserva los mismos nombres de clases/atributos
  para que el `state_dict` cargue sin cambios.
* El entrenamiento calcula también la pérdida de **validación** en cada época
  (en el notebook se creaba `val_loader` pero no se usaba).
* Las celdas de BLEU del notebook usan variables que no están definidas en el notebook tal como está
  (`pairs`, `train_dataset`, `val_dataset`); `scripts/evaluate.py` evalúa sobre las
  particiones reales `train/val/test`.
* `MultiHeadAttention` guarda los pesos de atención con `.detach()` (no afecta a los pesos del modelo).
