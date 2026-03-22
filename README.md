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
| `data_hf.py` | Dataset Multi30k (subset), tokenização BERT multilingue |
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
