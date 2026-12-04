# Sprint 6 — Pesos pré-treinados e fine-tuning (Capítulos 5.5, 6 e 7)

Até a Sprint 5 treinamos o nosso GPT **do zero**. Aqui adaptamos um modelo cujos pesos **já foram
treinados** (GPT-2 da OpenAI): carregamos esses pesos na arquitetura que implementamos (`GPTModel`,
Sprint 4) e fazemos fine-tuning para duas tarefas — **classificação de spam** e **seguir instruções**.

## Arquivos

| Arquivo | Entregável | O que faz |
|---|---|---|
| `load_pretrained.py` | 2 | Copia os pesos do GPT-2 (Hugging Face) para o nosso `GPTModel`, tensor por tensor; compara pesos aleatórios x pré-treinados (texto gerado, loss e perplexity) |
| `classification.py` | 3 e 4 | Leitura/balanceamento/divisão da base de SMS, `SpamDataset` (padding), troca da camada de saída, **freezing**, treino, acurácia, precisão, revocação, F1 |
| `finetune_classifier.py` | 3 e 4 | Pipeline completo: dados → modelo → ANTES → treino → DEPOIS (teste) → salva resultados |
| `evaluate_classifier.py` | 4 | Reavalia um classificador salvo no conjunto de teste, lista os erros, classifica texto avulso |
| `instruction.py` | 5 | Formato Alpaca, `InstructionDataset`, `Collate` (padding + alvo deslocado + `-100`), geração de respostas |
| `finetune_instruction.py` | 5 | Pipeline completo de instruction fine-tuning, com comparação antes/depois |
| `response_evaluation.py` | 5 | Avaliação das respostas: F1 de palavras com a referência e (opcional) nota de um modelo-juiz via Ollama |
| `test_finetuning.py` | — | 24 testes de sanidade (não precisam de internet nem tokenizer) |

Reaproveita `GPTModel`, `generate` (Sprint 4), `treinar_modelo`, `calc_loss_loader` e `salvar_checkpoint` (Sprint 5).

## Como rodar (a partir da RAIZ do repositório)

```
pip install -r requirements.txt
python Codes/SPRINT_6/test_finetuning.py                       # testes

# Entregável 2 — pesos pré-treinados (baixa o GPT-2 na 1ª vez)
python Codes/SPRINT_6/load_pretrained.py
python Codes/SPRINT_6/load_pretrained.py --prompt "Every effort moves you" --temperature 0.8 --top-k 25

# Entregáveis 3 e 4 — classificação (--dados: arquivo da pasta do Moodle)
python Codes/SPRINT_6/finetune_classifier.py --dados caminho/SMSSpamCollection
python Codes/SPRINT_6/finetune_classifier.py --dados caminho/SMSSpamCollection --n-blocos 2 --epochs 3
python Codes/SPRINT_6/evaluate_classifier.py --dados caminho/SMSSpamCollection

# Entregável 5 — instruction fine-tuning (--dados: JSON de instruções da pasta do Moodle)
python Codes/SPRINT_6/finetune_instruction.py --dados caminho/instruction-data.json
python Codes/SPRINT_6/finetune_instruction.py --dados ... --modelo gpt2-medium --ollama llama3
```

Teste rápido (poucos dados): `--limite 600 --epochs 1` na classificação; `--limite 100 --epochs 1 --n-respostas 3` nas instruções.
Resultados são gravados em `Experiments/results/sprint6/{pesos_pretreinados,classificacao,instrucoes}/`.

## Parâmetros padrão

| | Classificação | Instruction fine-tuning |
|---|---|---|
| Modelo | GPT-2 small (124M), contexto 1024, dropout 0.0, `qkv_bias=True` | idem (`--modelo gpt2-medium` opcional) |
| Dados | SMS balanceado, 70% treino / 10% val / 20% teste | instruções, 85% treino / 5% val / 10% teste |
| Treináveis | cabeça + `final_norm` + último bloco (`--n-blocos 1`) | todos os parâmetros |
| Otimizador | AdamW, `lr=5e-5`, `weight_decay=0.1` | AdamW, `lr=5e-5`, `weight_decay=0.1` |
| Épocas / lote | 5 / 8 | 2 / 8 |
| Seed | 123 | 123 |

## Observações

- **Mudança em relação à Sprint 4:** o GPT-2 original tem bias em Q, K e V, então o modelo é criado com
  `qkv_bias=True` (`montar_config`). O `out_head` do nosso modelo tem pesos próprios; o carregamento copia
  a matriz de embeddings (weight tying do GPT-2) para dentro dele.
- **Validação do carregamento:** `test_finetuning.py` compara os logits do nosso `GPTModel` com os do
  `GPT2LMHeadModel` do Hugging Face (pesos aleatórios, modelo minúsculo): a diferença fica na ordem de 1e-7.
- **Classificação usa o último token:** com atenção causal, só a última posição "enxerga" a mensagem inteira.
  Por isso os textos recebem padding à direita com `<|endoftext|>` e usamos `logits[:, -1, :]`.
- **Base balanceada:** a base de SMS tem ~87% de não spam; sem balancear, "sempre não spam" já daria ~87%.
- **Instruction FT:** os alvos de padding são `-100` (ignorados pelo `cross_entropy`), exceto o primeiro
  `<|endoftext|>`, que ensina o modelo a parar. `--mascarar-instrucao` faz a loss contar só a resposta.
- **Custo:** em CPU, o GPT-2 small leva minutos por época na classificação e bem mais nas instruções
  (contexto 1024). Se possível, rode no Colab/GPU. Os `.pt` não vão para o Git (`.gitignore`).
