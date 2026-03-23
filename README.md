# Unidade I — Laboratórios 04 e 05: Transformer from scratch + treino fim-a-fim

## Visão geral

- **Lab 04** (`lab4_transformer_complete_from_scratch.py`): Encoder–Decoder com atenção, FFN, Add & Norm e geração auto-regressiva (NumPy / PyTorch nos tensores).
- **Lab 05**: integração com **Hugging Face** (`datasets`, `transformers`), **loop de treino** (Adam, `CrossEntropyLoss` com `ignore_index` no padding) e **teste de overfitting** numa frase do subconjunto de treino.

### Ferramentas de IA (contrato pedagógico)

- **Tarefas 1 e 2** (carregar dataset, tokenizar, padding, especiais `[START]` / `[EOS]`): pode-se usar assistentes de IA para montar o pipeline de dados.
- **Tarefa 3 (forward / backward)**: o fluxo numérico passa pelas **mesmas classes e funções do Lab 04** (`EncoderBlock`, `DecoderBlock`, atenção, FFN, LayerNorm), instanciadas com `nn.Parameter` em `trainable_transformer.py`.

## Estrutura de ficheiros

| Ficheiro | Função |
|----------|--------|
| `lab4_transformer_complete_from_scratch.py` | Modelo base (Lab 04) |
| `data_hf.py` | Dataset Multi30k (subset), tokenização Marian (`Helsinki-NLP/opus-mt-en-de`) |
| `trainable_transformer.py` | Wrapper PyTorch treinável reutilizando blocos do Lab 04 |
| `lab5_train.py` | Script principal: treino + prova de overfitting |
| `requirements.txt` | Dependências |

## Ambiente

```powershell
cd "C:\Users\conra\Desktop\Lab 5"
py -m pip install -r requirements.txt
```

Na primeira execução, o `datasets` pode descarregar **bentrevett/multi30k** e o `transformers` os pesos do tokenizador (requer rede).

## Executar o Lab 04

```powershell
py lab4_transformer_complete_from_scratch.py
```

## Executar o Lab 05 (treino)

Exemplo (15 épocas, 1000 frases, batch 16):

```powershell
py lab5_train.py --epochs 15 --batch-size 16 --n-samples 1000
```

Argumentos úteis: `--lr`, `--max-src-len`, `--max-tgt-len`.

O script imprime o **loss médio por época** (deve descer ao longo das iterações num conjunto pequeno) e, no fim, a **geração greedy** para a primeira frase do treino (memorização / overfitting).

## Hiperparâmetros alinhados ao enunciado (Lab 05)

- `d_model = 128`, `d_k = d_model // 4` (intenção de 4 cabeças na dimensão de projeção; a arquitetura do Lab 04 mantém o mesmo mecanismo de atenção agregada).
- `N = 2` camadas no encoder e no decoder.
- Otimizador **Adam**, perda **CrossEntropy** com `ignore_index = pad_id`.

## Entrega (GitHub + tag)

```powershell
git init
git add .
git commit -m "Lab 05: treino fim-a-fim com HF datasets e Transformer do Lab 04"
git tag v1.0
git remote add origin <URL_DO_SEU_REPOSITORIO>
git push -u origin main
git push origin v1.0
```

(Ajuste o nome da branch se não for `main`.)

## Exemplo de saída (Lab 05)

Execução real em CPU com subset pequeno e 200 épocas — **loss** converge para valores muito baixos, **teacher forcing** 28/28 no primeiro exemplo e **geração greedy** reproduz a referência alemã (subtokens Marian).

Comando:

```powershell
py lab5_train.py --epochs 200 --batch-size 8 --n-samples 64 --max-src-len 32 --max-tgt-len 32 --lr 5e-4
```

Saída do terminal (cópia integral):

```text
PS C:\Users\conra\Desktop\Lab 5> py lab5_train.py --epochs 200 --batch-size 8 --n-samples 64 --max-src-len 32 --max-tgt-len 32 --lr 5e-4
Dispositivo: cpu (forçado para CPU no Lab 05)
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
C:\Users\conra\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\transformers\models\marian\tokenization_marian.py:176: UserWarning: Recommended: pip install sacremoses.
  warnings.warn("Recommended: pip install sacremoses.")
Vocabulário (tokenizer): 58103 | START=58101 EOS=58102 PAD=58100
Amostras: 64 | shapes enc=(64, 32) dec_in=(64, 31)
Época 01/200 — loss médio: 10.8338
Época 02/200 — loss médio: 9.8272
Época 03/200 — loss médio: 9.0306
Época 04/200 — loss médio: 8.2181
Época 05/200 — loss médio: 7.4151
Época 06/200 — loss médio: 6.7224
Época 07/200 — loss médio: 6.1811
Época 08/200 — loss médio: 5.7809
Época 09/200 — loss médio: 5.5469
Época 10/200 — loss médio: 5.3168
Época 11/200 — loss médio: 5.1395
Época 12/200 — loss médio: 4.9695
Época 13/200 — loss médio: 4.8437
Época 14/200 — loss médio: 4.7028
Época 15/200 — loss médio: 4.5560
Época 16/200 — loss médio: 4.4218
Época 17/200 — loss médio: 4.2712
Época 18/200 — loss médio: 4.1126
Época 19/200 — loss médio: 3.9469
Época 20/200 — loss médio: 3.7775
Época 21/200 — loss médio: 3.6401
Época 22/200 — loss médio: 3.4845
Época 23/200 — loss médio: 3.3186
Época 24/200 — loss médio: 3.1730
Época 25/200 — loss médio: 3.0202
Época 26/200 — loss médio: 2.8804
Época 27/200 — loss médio: 2.7443
Época 28/200 — loss médio: 2.6271
Época 29/200 — loss médio: 2.5235
Época 30/200 — loss médio: 2.4219
Época 31/200 — loss médio: 2.3022
Época 32/200 — loss médio: 2.1958
Época 33/200 — loss médio: 2.0962
Época 34/200 — loss médio: 2.0001
Época 35/200 — loss médio: 1.8919
Época 36/200 — loss médio: 1.8083
Época 37/200 — loss médio: 1.7174
Época 38/200 — loss médio: 1.6322
Época 39/200 — loss médio: 1.5409
Época 40/200 — loss médio: 1.4525
Época 41/200 — loss médio: 1.3763
Época 42/200 — loss médio: 1.2978
Época 43/200 — loss médio: 1.2165
Época 44/200 — loss médio: 1.1481
Época 45/200 — loss médio: 1.0991
Época 46/200 — loss médio: 1.0285
Época 47/200 — loss médio: 0.9591
Época 48/200 — loss médio: 0.8995
Época 49/200 — loss médio: 0.8494
Época 50/200 — loss médio: 0.7963
Época 51/200 — loss médio: 0.7448
Época 52/200 — loss médio: 0.6904
Época 53/200 — loss médio: 0.6437
Época 54/200 — loss médio: 0.5971
Época 55/200 — loss médio: 0.5649
Época 56/200 — loss médio: 0.5315
Época 57/200 — loss médio: 0.4947
Época 58/200 — loss médio: 0.4620
Época 59/200 — loss médio: 0.4358
Época 60/200 — loss médio: 0.4144
Época 61/200 — loss médio: 0.3859
Época 62/200 — loss médio: 0.3658
Época 63/200 — loss médio: 0.3416
Época 64/200 — loss médio: 0.3128
Época 65/200 — loss médio: 0.3063
Época 66/200 — loss médio: 0.2796
Época 67/200 — loss médio: 0.2687
Época 68/200 — loss médio: 0.2584
Época 69/200 — loss médio: 0.2480
Época 70/200 — loss médio: 0.2333
Época 71/200 — loss médio: 0.2279
Época 72/200 — loss médio: 0.2082
Época 73/200 — loss médio: 0.1988
Época 74/200 — loss médio: 0.1822
Época 75/200 — loss médio: 0.1744
Época 76/200 — loss médio: 0.1516
Época 77/200 — loss médio: 0.1457
Época 78/200 — loss médio: 0.1278
Época 79/200 — loss médio: 0.1130
Época 80/200 — loss médio: 0.1059
Época 81/200 — loss médio: 0.1110
Época 82/200 — loss médio: 0.0940
Época 83/200 — loss médio: 0.0866
Época 84/200 — loss médio: 0.1019
Época 85/200 — loss médio: 0.0760
Época 86/200 — loss médio: 0.0730
Época 87/200 — loss médio: 0.0568
Época 88/200 — loss médio: 0.0488
Época 89/200 — loss médio: 0.0515
Época 90/200 — loss médio: 0.0560
Época 91/200 — loss médio: 0.0505
Época 92/200 — loss médio: 0.0357
Época 93/200 — loss médio: 0.0369
Época 94/200 — loss médio: 0.0406
Época 95/200 — loss médio: 0.0292
Época 96/200 — loss médio: 0.0237
Época 97/200 — loss médio: 0.0334
Época 98/200 — loss médio: 0.0268
Época 99/200 — loss médio: 0.0296
Época 100/200 — loss médio: 0.0206
Época 101/200 — loss médio: 0.0236
Época 102/200 — loss médio: 0.0262
Época 103/200 — loss médio: 0.0162
Época 104/200 — loss médio: 0.0124
Época 105/200 — loss médio: 0.0097
Época 106/200 — loss médio: 0.0080
Época 107/200 — loss médio: 0.0069
Época 108/200 — loss médio: 0.0063
Época 109/200 — loss médio: 0.0058
Época 110/200 — loss médio: 0.0054
Época 111/200 — loss médio: 0.0052
Época 112/200 — loss médio: 0.0050
Época 113/200 — loss médio: 0.0048
Época 114/200 — loss médio: 0.0046
Época 115/200 — loss médio: 0.0045
Época 116/200 — loss médio: 0.0043
Época 117/200 — loss médio: 0.0042
Época 118/200 — loss médio: 0.0041
Época 119/200 — loss médio: 0.0040
Época 120/200 — loss médio: 0.0039
Época 121/200 — loss médio: 0.0038
Época 122/200 — loss médio: 0.0037
Época 123/200 — loss médio: 0.0036
Época 124/200 — loss médio: 0.0035
Época 125/200 — loss médio: 0.0034
Época 126/200 — loss médio: 0.0033
Época 127/200 — loss médio: 0.0032
Época 128/200 — loss médio: 0.0032
Época 129/200 — loss médio: 0.0031
Época 130/200 — loss médio: 0.0030
Época 131/200 — loss médio: 0.0030
Época 132/200 — loss médio: 0.0029
Época 133/200 — loss médio: 0.0028
Época 134/200 — loss médio: 0.0028
Época 135/200 — loss médio: 0.0027
Época 136/200 — loss médio: 0.0027
Época 137/200 — loss médio: 0.0026
Época 138/200 — loss médio: 0.0026
Época 139/200 — loss médio: 0.0025
Época 140/200 — loss médio: 0.0025
Época 141/200 — loss médio: 0.0024
Época 142/200 — loss médio: 0.0024
Época 143/200 — loss médio: 0.0023
Época 144/200 — loss médio: 0.0023
Época 145/200 — loss médio: 0.0023
Época 146/200 — loss médio: 0.0022
Época 147/200 — loss médio: 0.0022
Época 148/200 — loss médio: 0.0021
Época 149/200 — loss médio: 0.0021
Época 150/200 — loss médio: 0.0021
Época 151/200 — loss médio: 0.0020
Época 152/200 — loss médio: 0.0020
Época 153/200 — loss médio: 0.0020
Época 154/200 — loss médio: 0.0019
Época 155/200 — loss médio: 0.0019
Época 156/200 — loss médio: 0.0019
Época 157/200 — loss médio: 0.0019
Época 158/200 — loss médio: 0.0018
Época 159/200 — loss médio: 0.0018
Época 160/200 — loss médio: 0.0018
Época 161/200 — loss médio: 0.0017
Época 162/200 — loss médio: 0.0017
Época 163/200 — loss médio: 0.0017
Época 164/200 — loss médio: 0.0017
Época 165/200 — loss médio: 0.0017
Época 166/200 — loss médio: 0.0016
Época 167/200 — loss médio: 0.0016
Época 168/200 — loss médio: 0.0016
Época 169/200 — loss médio: 0.0016
Época 170/200 — loss médio: 0.0015
Época 171/200 — loss médio: 0.0015
Época 172/200 — loss médio: 0.0015
Época 173/200 — loss médio: 0.0015
Época 174/200 — loss médio: 0.0015
Época 175/200 — loss médio: 0.0014
Época 176/200 — loss médio: 0.0014
Época 177/200 — loss médio: 0.0014
Época 178/200 — loss médio: 0.0014
Época 179/200 — loss médio: 0.0014
Época 180/200 — loss médio: 0.0014
Época 181/200 — loss médio: 0.0013
Época 182/200 — loss médio: 0.0013
Época 183/200 — loss médio: 0.0013
Época 184/200 — loss médio: 0.0013
Época 185/200 — loss médio: 0.0013
Época 186/200 — loss médio: 0.0013
Época 187/200 — loss médio: 0.0012
Época 188/200 — loss médio: 0.0012
Época 189/200 — loss médio: 0.0012
Época 190/200 — loss médio: 0.0012
Época 191/200 — loss médio: 0.0012
Época 192/200 — loss médio: 0.0012
Época 193/200 — loss médio: 0.0012
Época 194/200 — loss médio: 0.0011
Época 195/200 — loss médio: 0.0011
Época 196/200 — loss médio: 0.0011
Época 197/200 — loss médio: 0.0011
Época 198/200 — loss médio: 0.0011
Época 199/200 — loss médio: 0.0011
Época 200/200 — loss médio: 0.0011
Diagnóstico teacher forcing (exemplo idx=0): 28/28 tokens previstos corretamente (prefixo dourado no decoder).


======================================================================
Teste de overfitting (frase vista no treino)
======================================================================
Fonte (en): Two young, White males are outside near many bushes.
Referência (de): Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.
IDs gerados: [58101, 589, 7554, 7861, 22012, 95, 197, 5192, 18, 17694, 34, 731, 7199, 82, 49, 4407, 15, 5, 9, 394, 1258, 1578, 5154, 526, 45, 14243, 3351, 3, 58102]
Tokens: [START] ▁Z wei ▁ju nge ▁we i ß e ▁Mä n ner ▁sin d ▁im ▁Frei en ▁in ▁der ▁N ä he ▁vi el er ▁Bü sche . [EOS]
Texto decodificado (aprox.): [START] Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.[EOS]
```

*(Os avisos de caminho `C:\Users\conra\...` refletem a máquina onde a corrida foi feita; em outros PCs os caminhos podem variar.)*
