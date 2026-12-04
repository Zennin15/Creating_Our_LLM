"""
Fine-tuning para SEGUIR INSTRUÇÕES — Capítulo 7.

Diferença para a classificação (Capítulo 6): aqui NÃO trocamos a camada de saída.
O modelo continua prevendo o próximo token (out_head: emb_dim -> vocab_size); o que
muda são os DADOS. Em vez de texto corrido, treinamos com exemplos no formato

    instrução  (o que fazer)  +  entrada opcional (o contexto)  ->  resposta esperada

e o modelo aprende que, depois de "### Response:", deve escrever a resposta pedida —
em vez de apenas continuar o texto. É assim que um modelo "de completar texto" vira
algo parecido com um assistente.

Um exemplo do dataset (JSON, uma lista de objetos com 3 campos):
    {"instruction": "Rewrite the sentence in passive voice.",
     "input": "The cat chased the mouse.",
     "output": "The mouse was chased by the cat."}
O campo "input" pode ser vazio (ex.: "What is the capital of France?").

Etapas de preparação dos dados:
    1. FORMATAR   cada exemplo vira um texto único no estilo Alpaca (formatar_entrada_alpaca
                  + "### Response:" + resposta)
    2. TOKENIZAR  texto -> Token IDs
    3. LOTES      sequências de tamanhos diferentes são completadas com padding até o
                  tamanho da MAIOR do lote (collate), formando um tensor (B, T)
    4. ALVOS      alvo = entrada deslocada 1 token (como no pré-treino). As posições de
                  padding recebem -100, que o cross_entropy IGNORA — senão o modelo
                  seria punido por "errar" tokens de enchimento.
"""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

PAD_TOKEN_ID = 50256       # <|endoftext|>: usado como padding E como "fim da resposta"
IGNORE_INDEX = -100        # valor que F.cross_entropy ignora por padrão


def carregar_instrucoes(caminho):
    """Lê o dataset de instruções (lista de {instruction, input, output})."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    for i, d in enumerate(dados):
        if "instruction" not in d or "output" not in d:
            raise ValueError(f"Exemplo {i} sem 'instruction'/'output': {list(d)}")
        d.setdefault("input", "")
    return dados


def formatar_entrada_alpaca(entry):
    """
    A parte que o modelo RECEBE (instrução + entrada), no estilo Alpaca.
    A resposta NÃO entra aqui: na inferência é isto que damos ao modelo, e ele continua dali.
    """
    instrucao = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    entrada = f"\n\n### Input:\n{entry['input']}" if entry.get("input") else ""
    return instrucao + entrada


def formatar_exemplo_completo(entry):
    """Texto de TREINO = entrada formatada + '### Response:' + resposta esperada."""
    return formatar_entrada_alpaca(entry) + f"\n\n### Response:\n{entry['output']}"


def dividir_instrucoes(dados, prop_treino=0.85, prop_val=0.05, seed=123):
    """Embaralha e divide em treino 85% / validação 5% / teste 10% (o resto)."""
    d = list(dados)
    random.Random(seed).shuffle(d)
    a = int(len(d) * prop_treino)
    b = a + int(len(d) * prop_val)
    return d[:a], d[a:b], d[b:]


class InstructionDataset(Dataset):
    """
    Cada item: (token_ids, tamanho_do_prompt). O tamanho do prompt (instrução + entrada +
    '### Response:') permite, opcionalmente, mascarar a instrução na loss (ver Collate).
    """

    def __init__(self, dados, tokenizer):
        self.dados = dados
        self.itens = []
        for entry in dados:
            completo = tokenizer.encode(formatar_exemplo_completo(entry))
            prompt = tokenizer.encode(formatar_entrada_alpaca(entry) + "\n\n### Response:\n")
            self.itens.append((completo, len(prompt)))

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        return self.itens[i]


class Collate:
    """
    Junta N exemplos num lote (use como collate_fn do DataLoader).

      * adiciona UM <|endoftext|> ao fim de cada exemplo (o modelo aprende a "parar");
      * completa com padding até o tamanho do maior exemplo do lote;
      * entrada = tokens[:-1]; alvo = tokens[1:] (deslocado em 1);
      * no alvo, padding vira -100 (ignorado), EXCETO o 1º <|endoftext|> de cada exemplo,
        que é mantido para o modelo aprender a terminar a resposta;
      * max_len trunca exemplos muito longos (economiza memória);
      * mascarar_instrucao=True também põe -100 nos tokens do prompt, de modo que a loss
        conte só a RESPOSTA (variante discutida no livro; padrão False, como no livro).
    """

    def __init__(self, pad_token_id=PAD_TOKEN_ID, ignore_index=IGNORE_INDEX, max_len=None,
                 mascarar_instrucao=False):
        self.pad, self.ignore, self.max_len, self.mascarar = pad_token_id, ignore_index, max_len, mascarar_instrucao

    def __call__(self, lote):
        sequencias = []
        for ids, n_prompt in lote:
            sequencias.append((list(ids) + [self.pad], n_prompt))
        # cada sequência já inclui o <|endoftext|> final; entrada = [:-1] e alvo = [1:] ficam com
        # (tamanho - 1) posições, ou seja, o tamanho da maior sequência SEM o eos.
        tamanho = max(len(s) for s, _ in sequencias)
        entradas, alvos = [], []
        for seq, n_prompt in sequencias:
            padded = seq + [self.pad] * (tamanho - len(seq))
            x = torch.tensor(padded[:-1])
            y = torch.tensor(padded[1:])
            pad_pos = (y == self.pad).nonzero().squeeze(-1)
            if pad_pos.numel() > 1:                 # mantém o 1º pad (o <|endoftext|> real)
                y[pad_pos[1:]] = self.ignore
            if self.mascarar:
                y[:max(n_prompt - 1, 0)] = self.ignore
            if self.max_len is not None:
                x, y = x[:self.max_len], y[:self.max_len]
            entradas.append(x)
            alvos.append(y)
        return torch.stack(entradas), torch.stack(alvos)


@torch.no_grad()
def gerar_resposta(model, entry, tokenizer, device, max_new_tokens=256, temperature=0.0, top_k=None):
    """Dá instrução+entrada ao modelo e devolve só o texto que ele escreveu depois de '### Response:'."""
    from generate import generate, text_to_token_ids
    prompt = formatar_entrada_alpaca(entry) + "\n\n### Response:\n"
    ids = text_to_token_ids(prompt, tokenizer).to(device)
    saida = generate(model, ids, max_new_tokens, model.context_length, temperature=temperature,
                     top_k=top_k, eos_id=PAD_TOKEN_ID)
    novo = tokenizer.decode(saida[0, ids.shape[1]:].tolist())
    return novo.replace("<|endoftext|>", "").strip()
