"""
Fine-tuning para CLASSIFICAÇÃO — Capítulo 6.

Tarefa: dada uma mensagem de texto (SMS), dizer se é SPAM (1) ou NÃO SPAM (0).

Ideia: o GPT pré-treinado já "entende" texto. Em vez de prever o próximo token
(50257 classes = vocabulário), queremos escolher entre 2 classes. Para isso:

    1. DADOS      texto -> Token IDs, todos com o MESMO tamanho (padding com <|endoftext|>)
    2. CABEÇA     trocamos a camada de saída  Linear(emb_dim -> 50257)
                  por uma Classification Head  Linear(emb_dim -> 2)
    3. FREEZING   congelamos (requires_grad=False) quase tudo, e deixamos treináveis
                  só a cabeça, a LayerNorm final e os últimos blocos Transformer
    4. SAÍDA      o modelo devolve logits (B, T, 2). Usamos os logits do ÚLTIMO token:
                  por causa da atenção CAUSAL, só o último token "enxerga" a mensagem
                  inteira (os anteriores só enxergam o que veio antes deles).
    5. TREINO     cross-entropy entre esses 2 logits e o rótulo verdadeiro

Por que congelar? (a) Menos parâmetros para atualizar = treino muito mais rápido e
barato; (b) preserva o conhecimento do pré-treinamento; (c) com poucos dados,
treinar tudo tende a causar sobreajuste e "esquecimento catastrófico".
"""

import csv
import io
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

PAD_TOKEN_ID = 50256  # <|endoftext|> no tokenizer do GPT-2
ROTULOS = {0: "não spam", 1: "spam"}


# ----------------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------------
def _ler_texto(caminho):
    bruto = Path(caminho).read_bytes()
    try:
        return bruto.decode("utf-8")
    except UnicodeDecodeError:
        return bruto.decode("latin-1")   # o spam.csv do Kaggle usa latin-1


def _rotulo_para_int(valor):
    v = str(valor).strip().lower()
    if v in ("spam", "1", "true"):
        return 1
    if v in ("ham", "não spam", "nao spam", "not spam", "0", "false"):
        return 0
    raise ValueError(f"Rótulo desconhecido: {valor!r} (esperado spam/ham ou 1/0)")


def ler_dataset_spam(caminho):
    """
    Lê a base de SMS e devolve uma lista de (rotulo_int, texto), com spam=1 e ham=0.
    Aceita os formatos mais comuns:
      * SMSSpamCollection (TSV sem cabeçalho):  ham<TAB>texto
      * CSV com cabeçalho (label/v1/category/class  +  text/v2/message/sms)
    """
    conteudo = _ler_texto(caminho)
    primeira = conteudo.lstrip().split("\n", 1)[0]
    registros = []

    if "\t" in primeira and primeira.split("\t", 1)[0].strip().lower() in ("ham", "spam", "label"):
        for linha in conteudo.splitlines():
            if "\t" not in linha:
                continue
            rot, txt = linha.split("\t", 1)
            if rot.strip().lower() == "label":     # cabeçalho
                continue
            registros.append((_rotulo_para_int(rot), txt.strip()))
    else:
        leitor = csv.reader(io.StringIO(conteudo))
        cab = [c.strip().lower() for c in next(leitor)]
        col_rot = next((i for i, c in enumerate(cab) if c in ("label", "v1", "category", "class", "type")), None)
        col_txt = next((i for i, c in enumerate(cab) if c in ("text", "v2", "message", "sms", "content")), None)
        if col_rot is None or col_txt is None:
            raise ValueError(f"Não achei as colunas de rótulo/texto no cabeçalho: {cab}")
        for linha in leitor:
            if len(linha) > max(col_rot, col_txt) and linha[col_txt].strip():
                registros.append((_rotulo_para_int(linha[col_rot]), linha[col_txt].strip()))
    if not registros:
        raise ValueError("Nenhum registro lido; confira o formato do arquivo.")
    return registros


def balancear(registros, seed=123):
    """
    Sub-amostra a classe majoritária até ficar com o mesmo nº de exemplos da minoritária.
    Na base de SMS há ~87% de ham: sem balancear, um modelo que sempre diz "não spam"
    já teria ~87% de acurácia sem aprender nada (ver Analise_Resultados).
    """
    rng = random.Random(seed)
    por_classe = {0: [], 1: []}
    for r in registros:
        por_classe[r[0]].append(r)
    n = min(len(por_classe[0]), len(por_classe[1]))
    saida = rng.sample(por_classe[0], n) + rng.sample(por_classe[1], n)
    rng.shuffle(saida)
    return saida


def dividir(registros, prop_treino=0.7, prop_val=0.1, seed=123):
    """Embaralha e divide em treino / validação / teste (o resto, 20% por padrão)."""
    r = list(registros)
    random.Random(seed).shuffle(r)
    a = int(len(r) * prop_treino)
    b = a + int(len(r) * prop_val)
    return r[:a], r[a:b], r[b:]


class SpamDataset(Dataset):
    """
    Cada item: (token_ids, rotulo), com token_ids de tamanho FIXO = max_length.
      * textos maiores que max_length são TRUNCADOS;
      * textos menores recebem PADDING com <|endoftext|> (50256) no final.
    Tamanho fixo é necessário para empilhar vários exemplos num único tensor (lote).
    max_length=None -> usa o tamanho do maior texto desta base (use o do TREINO nas
    bases de validação/teste, para todos terem o mesmo formato).
    """

    def __init__(self, registros, tokenizer, max_length=None, pad_token_id=PAD_TOKEN_ID):
        self.rotulos = [r[0] for r in registros]
        codificados = [tokenizer.encode(r[1]) for r in registros]
        if max_length is None:
            max_length = max(len(c) for c in codificados)
        self.max_length = max_length
        self.ids = []
        for c in codificados:
            c = c[:max_length]
            c = c + [pad_token_id] * (max_length - len(c))
            self.ids.append(torch.tensor(c))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], torch.tensor(self.rotulos[i])


# ----------------------------------------------------------------------------
# 2 e 3. CABEÇA DE CLASSIFICAÇÃO + FREEZING
# ----------------------------------------------------------------------------
def contar_parametros_treinaveis(model):
    total = sum(p.numel() for p in model.parameters())
    treinaveis = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "treinaveis": treinaveis, "congelados": total - treinaveis}


def preparar_para_classificacao(model, num_classes=2, n_blocos_treinaveis=1):
    """
    Adapta um GPTModel pré-treinado para classificação (modifica `model` no lugar):

      1. congela TODOS os parâmetros;
      2. troca out_head (emb_dim -> vocab_size) por uma Classification Head
         (emb_dim -> num_classes). Parâmetros criados agora já nascem treináveis;
      3. descongela a LayerNorm final e os últimos `n_blocos_treinaveis` blocos.

    n_blocos_treinaveis:  0 = só a cabeça (a mais barata)
                          1 = cabeça + final_norm + último bloco (padrão do livro)
                          k = os k últimos blocos     |   -1 = todos (fine-tuning completo)
    Por que os ÚLTIMOS blocos? As camadas iniciais aprendem padrões gerais da língua
    (úteis para qualquer tarefa); as finais são mais específicas da tarefa original
    (prever próximo token) e por isso as que mais precisam se adaptar.
    """
    for p in model.parameters():
        p.requires_grad = False

    emb_dim = model.tok_emb.weight.shape[1]
    model.out_head = nn.Linear(emb_dim, num_classes)   # Classification Head (treinável)

    n_blocos = len(model.trf_blocks)
    if n_blocos_treinaveis != 0:
        for p in model.final_norm.parameters():
            p.requires_grad = True
        alvo = model.trf_blocks if n_blocos_treinaveis < 0 else model.trf_blocks[n_blocos - n_blocos_treinaveis:]
        for bloco in alvo:
            for p in bloco.parameters():
                p.requires_grad = True
        if n_blocos_treinaveis < 0:        # fine-tuning completo: embeddings também
            for p in list(model.tok_emb.parameters()) + list(model.pos_emb.parameters()):
                p.requires_grad = True
    return model


# ----------------------------------------------------------------------------
# 4 e 5. SAÍDA, PERDA, ACURÁCIA E MÉTRICAS
# ----------------------------------------------------------------------------
def logits_classe(model, x):
    """(B, T) -> (B, num_classes): logits do ÚLTIMO token (o único que viu a mensagem toda)."""
    return model(x)[:, -1, :]


def calc_loss_batch_cls(x, y, model, device):
    x, y = x.to(device), y.to(device)
    return F.cross_entropy(logits_classe(model, x), y)


@torch.no_grad()
def prever_loader(loader, model, device, num_batches=None):
    """Roda o modelo (modo eval) sobre o loader. Devolve (y_verdadeiro, y_previsto) como listas."""
    estava = model.training
    model.eval()
    verdade, previsto = [], []
    for i, (x, y) in enumerate(loader):
        if num_batches is not None and i >= num_batches:
            break
        pred = logits_classe(model, x.to(device)).argmax(dim=-1).cpu()
        verdade += y.tolist()
        previsto += pred.tolist()
    model.train(estava)
    return verdade, previsto


def calc_accuracy_loader(loader, model, device, num_batches=None):
    """Classification Accuracy = acertos / total."""
    verdade, previsto = prever_loader(loader, model, device, num_batches)
    if not verdade:
        return float("nan")
    return sum(v == p for v, p in zip(verdade, previsto)) / len(verdade)


@torch.no_grad()
def calc_loss_loader_cls(loader, model, device, num_batches=None):
    estava = model.training
    model.eval()
    n = len(loader) if num_batches is None else min(num_batches, len(loader))
    if n == 0:
        return float("nan")
    total = 0.0
    for i, (x, y) in enumerate(loader):
        if i >= n:
            break
        total += calc_loss_batch_cls(x, y, model, device).item()
    model.train(estava)
    return total / n


def metricas_classificacao(verdade, previsto, positivo=1):
    """
    Matriz de confusão e métricas, tratando `positivo` (spam) como classe de interesse:
      acurácia  = (TP+TN) / total
      precisão  = TP / (TP+FP)   dos que o modelo chamou de spam, quantos eram?
      revocação = TP / (TP+FN)   dos spams que existem, quantos o modelo achou?
      F1        = média harmônica de precisão e revocação
    """
    tp = sum(1 for v, p in zip(verdade, previsto) if v == positivo and p == positivo)
    fp = sum(1 for v, p in zip(verdade, previsto) if v != positivo and p == positivo)
    fn = sum(1 for v, p in zip(verdade, previsto) if v == positivo and p != positivo)
    tn = len(verdade) - tp - fp - fn
    div = lambda a, b: a / b if b else 0.0
    prec, rev = div(tp, tp + fp), div(tp, tp + fn)
    return {"n": len(verdade), "acuracia": div(tp + tn, len(verdade)), "precisao": prec,
            "revocacao": rev, "f1": div(2 * prec * rev, prec + rev),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def avaliar_loader(loader, model, device):
    verdade, previsto = prever_loader(loader, model, device)
    return metricas_classificacao(verdade, previsto)


@torch.no_grad()
def classificar_texto(texto, model, tokenizer, device, max_length, pad_token_id=PAD_TOKEN_ID):
    """
    Recebe um texto e devolve (rotulo_int, rotulo_str, prob_spam).
    Faz o mesmo pré-processamento do treino: truncar em max_length e completar com padding.
    """
    estava = model.training
    model.eval()
    max_length = min(max_length, model.context_length)
    ids = tokenizer.encode(texto)[:max_length]
    ids = ids + [pad_token_id] * (max_length - len(ids))
    logits = logits_classe(model, torch.tensor(ids, device=device).unsqueeze(0))
    probs = torch.softmax(logits, dim=-1)[0]
    classe = int(probs.argmax())
    model.train(estava)
    return classe, ROTULOS[classe], float(probs[1])


# ----------------------------------------------------------------------------
# TREINO
# ----------------------------------------------------------------------------
def treinar_classificador(model, train_loader, val_loader, optimizer, device, num_epochs,
                          eval_freq=50, eval_iter=5, verbose=True):
    """
    Laço de treino (mesmo esqueleto da Sprint 5: zero_grad -> loss -> backward -> step).
    Registra loss de treino/validação a cada `eval_freq` passos e a acurácia ao fim de cada época.
    """
    h = {"passos": [], "train_loss": [], "val_loss": [], "epoca": [],
         "train_acc": [], "val_acc": [], "segundos": 0.0}
    passo = 0
    t0 = time.perf_counter()
    for epoca in range(num_epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch_cls(x, y, model, device)
            loss.backward()          # gradientes só nos parâmetros com requires_grad=True
            optimizer.step()
            passo += 1
            if passo % eval_freq == 0:
                tl = calc_loss_loader_cls(train_loader, model, device, eval_iter)
                vl = calc_loss_loader_cls(val_loader, model, device, eval_iter)
                h["passos"].append(passo); h["train_loss"].append(tl); h["val_loss"].append(vl)
                if verbose:
                    print(f"Época {epoca + 1} (passo {passo:>5}) | loss treino {tl:.3f} | loss val {vl:.3f}")
        ta = calc_accuracy_loader(train_loader, model, device, eval_iter)
        va = calc_accuracy_loader(val_loader, model, device, eval_iter)
        h["epoca"].append(epoca + 1); h["train_acc"].append(ta); h["val_acc"].append(va)
        if verbose:
            print(f"   fim da época {epoca + 1}: acurácia treino {ta:.1%} | acurácia val {va:.1%}")
    h["segundos"] = time.perf_counter() - t0
    return h


# ----------------------------------------------------------------------------
# CHECKPOINT DO CLASSIFICADOR
# ----------------------------------------------------------------------------
def salvar_classificador(caminho, model, model_config, num_classes, max_length, train_config=None, extra=None):
    """Guarda os pesos + o necessário para reconstruir (config, nº de classes, max_length)."""
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "model_config": dict(model_config),
                "num_classes": num_classes, "max_length": max_length,
                "train_config": train_config or {}, "extra": extra or {}}, caminho)


def carregar_classificador(caminho, device="cpu"):
    """Reconstrói GPTModel -> troca a cabeça -> carrega pesos. Devolve (model, meta)."""
    from gpt_model import GPTModel
    meta = torch.load(caminho, map_location=device, weights_only=True)
    model = GPTModel(meta["model_config"])
    preparar_para_classificacao(model, meta["num_classes"], 0)   # só para criar a cabeça certa
    model.load_state_dict(meta["model_state_dict"])
    return model.to(device).eval(), meta
