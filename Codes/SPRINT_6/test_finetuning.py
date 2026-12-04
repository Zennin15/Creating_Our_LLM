"""
Testes de sanidade da Sprint 6 (pesos pré-treinados, classificação, instruction fine-tuning).
Não precisam de internet nem do tiktoken: usam um tokenizer de bytes (vocabulário de 256
tokens, padding = 255, valor que nunca aparece em UTF-8 válido) e modelos minúsculos.

O teste de carregamento de pesos compara o NOSSO GPTModel com o GPT2LMHeadModel do Hugging Face
(criado com pesos aleatórios, sem baixar nada): se os logits forem iguais, o mapeamento
de pesos está correto. Esse teste é pulado se `transformers` não estiver instalado.

Como rodar (a partir da RAIZ do repositório):
    python Codes/SPRINT_6/test_finetuning.py
"""

import sys
import tempfile
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[2]
for sprint in ("SPRINT_2", "SPRINT_3", "SPRINT_4", "SPRINT_5", "SPRINT_6"):
    sys.path.insert(0, str(RAIZ / "Codes" / sprint))

from gpt_model import GPTModel  # noqa: E402
from classification import (  # noqa: E402
    SpamDataset, balancear, calc_accuracy_loader, calc_loss_batch_cls, carregar_classificador,
    classificar_texto, contar_parametros_treinaveis, dividir, ler_dataset_spam,
    metricas_classificacao, preparar_para_classificacao, salvar_classificador,
    treinar_classificador)
from instruction import (Collate, InstructionDataset, IGNORE_INDEX, dividir_instrucoes,  # noqa: E402
                         formatar_entrada_alpaca, formatar_exemplo_completo, gerar_resposta)
from load_pretrained import carregar_pesos_no_gpt, montar_config  # noqa: E402
from response_evaluation import acerto_exato, avaliar_sobreposicao, f1_palavras  # noqa: E402

PAD = 255
DEV = torch.device("cpu")


class ByteTokenizer:
    n_vocab = 256

    def encode(self, texto, allowed_special=None):
        return list(texto.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


TOK = ByteTokenizer()


def cfg_mini(**kw):
    c = {"vocab_size": 256, "context_length": 64, "emb_dim": 32, "n_heads": 4, "n_layers": 3,
         "drop_rate": 0.0, "qkv_bias": True}
    c.update(kw)
    return c


# --------------------------- Entregável 2: pesos pré-treinados ---------------------------
def teste_pesos_do_gpt2_reproduzem_logits_do_hugging_face():
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        print("      (pulado: transformers não instalado)")
        return
    torch.manual_seed(0)
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=3, n_head=4,
                                    resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, bos_token_id=0,
                                    eos_token_id=0)).eval()
    nosso = GPTModel(cfg_mini()).eval()
    carregar_pesos_no_gpt(nosso, hf.state_dict())
    x = torch.randint(0, 256, (2, 20))
    assert (nosso(x) - hf(x).logits).abs().max().item() < 1e-4


def teste_contexto_menor_corta_pesos_de_posicao():
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        return
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=3, n_head=4,
                                    resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, bos_token_id=0,
                                    eos_token_id=0)).eval()
    nosso = GPTModel(cfg_mini(context_length=32)).eval()
    carregar_pesos_no_gpt(nosso, hf.state_dict())
    x = torch.randint(0, 256, (1, 16))
    assert (nosso(x) - hf(x).logits).abs().max().item() < 1e-4


def teste_formato_incompativel_gera_erro():
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        return
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=3, n_head=4,
                                    bos_token_id=0, eos_token_id=0))
    errado = GPTModel(cfg_mini(emb_dim=48))     # emb_dim diferente do GPT-2 carregado
    try:
        carregar_pesos_no_gpt(errado, hf.state_dict())
    except (ValueError, RuntimeError):
        return
    raise AssertionError("deveria falhar com formatos incompatíveis")


def teste_montar_config_usa_qkv_bias():
    c = montar_config("gpt2-small")
    assert c["qkv_bias"] is True and c["emb_dim"] == 768 and c["n_layers"] == 12 and c["context_length"] == 1024
    assert montar_config("gpt2-medium")["n_heads"] == 16


# ----------------------------------- Entregável 3: dados -----------------------------------
def teste_leitura_tsv_e_csv():
    with tempfile.TemporaryDirectory() as d:
        tsv = Path(d) / "SMSSpamCollection"
        tsv.write_text("ham\tHi there\nspam\tWIN a prize now\nham\tsee you\n", encoding="utf-8")
        assert ler_dataset_spam(tsv) == [(0, "Hi there"), (1, "WIN a prize now"), (0, "see you")]
        csv_ = Path(d) / "spam.csv"
        csv_.write_bytes("v1,v2,x\nham,caf\xe9 ok,\nspam,\"call, now\",\n".encode("latin-1"))
        assert ler_dataset_spam(csv_) == [(0, "café ok"), (1, "call, now")]


def teste_balancear_e_dividir():
    reg = [(0, f"h{i}") for i in range(90)] + [(1, f"s{i}") for i in range(10)]
    bal = balancear(reg, seed=1)
    assert sum(r[0] for r in bal) == 10 and len(bal) == 20
    tr, va, te = dividir(bal, 0.7, 0.1, seed=1)
    assert (len(tr), len(va), len(te)) == (14, 2, 4)
    assert not (set(tr) & set(te)) and not (set(tr) & set(va)) and not (set(va) & set(te))
    assert dividir(bal, seed=1)[0] == dividir(bal, seed=1)[0]          # reprodutível


def teste_dataset_padding_e_truncamento():
    reg = [(1, "abcdef"), (0, "ab")]
    ds = SpamDataset(reg, TOK, max_length=4, pad_token_id=PAD)
    assert all(len(x) == 4 for x, _ in ds)
    assert ds[0][0].tolist() == list(b"abcd")                           # truncado
    assert ds[1][0].tolist() == list(b"ab") + [PAD, PAD]                # com padding
    assert ds[0][1].item() == 1
    assert SpamDataset(reg, TOK, pad_token_id=PAD).max_length == 6       # None -> maior texto


# ------------------------------ Entregável 3: freezing e cabeça ------------------------------
def _cabeca_e_treinaveis(n):
    m = GPTModel(cfg_mini())
    total_antes = sum(p.numel() for p in m.parameters())
    preparar_para_classificacao(m, 2, n)
    nomes = {nome.split(".")[0] + ("." + nome.split(".")[1] if nome.startswith("trf_blocks") else "")
             for nome, p in m.named_parameters() if p.requires_grad}
    return m, nomes, total_antes


def teste_cabeca_de_classificacao_tem_2_saidas():
    m, _, _ = _cabeca_e_treinaveis(1)
    assert m.out_head.weight.shape == (2, 32) and m.out_head.bias is not None
    assert m(torch.randint(0, 256, (3, 10))).shape == (3, 10, 2)


def teste_freezing_so_cabeca():
    _, nomes, _ = _cabeca_e_treinaveis(0)
    assert nomes == {"out_head"}


def teste_freezing_ultimo_bloco():
    _, nomes, _ = _cabeca_e_treinaveis(1)
    assert nomes == {"out_head", "final_norm", "trf_blocks.2"}


def teste_freezing_dois_blocos_e_todos():
    assert _cabeca_e_treinaveis(2)[1] == {"out_head", "final_norm", "trf_blocks.1", "trf_blocks.2"}
    m, nomes, _ = _cabeca_e_treinaveis(-1)
    assert all(p.requires_grad for p in m.parameters())
    assert contar_parametros_treinaveis(m)["congelados"] == 0


def teste_congelados_nao_mudam_e_treinaveis_mudam():
    torch.manual_seed(0)
    m = GPTModel(cfg_mini())
    preparar_para_classificacao(m, 2, 1)
    antes = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    x, y = torch.randint(0, 256, (4, 10)), torch.tensor([0, 1, 0, 1])
    opt.zero_grad(); calc_loss_batch_cls(x, y, m, DEV).backward(); opt.step()
    for n, p in m.named_parameters():
        mudou = not torch.equal(antes[n], p.detach())
        assert mudou == p.requires_grad, f"{n}: mudou={mudou}, requires_grad={p.requires_grad}"


def teste_usa_logits_do_ultimo_token():
    m = GPTModel(cfg_mini()).eval()
    preparar_para_classificacao(m, 2, 0)
    x = torch.randint(0, 256, (2, 7))
    assert torch.allclose(m(x)[:, -1, :], m(x)[:, -1, :]) and m(x)[:, -1, :].shape == (2, 2)


# --------------------------------- Entregável 4: métricas ---------------------------------
def teste_metricas_de_classificacao():
    verdade = [1, 1, 1, 0, 0, 0, 0, 0]
    previsto = [1, 1, 0, 1, 0, 0, 0, 0]
    m = metricas_classificacao(verdade, previsto)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert abs(m["acuracia"] - 6 / 8) < 1e-9
    assert abs(m["precisao"] - 2 / 3) < 1e-9 and abs(m["revocacao"] - 2 / 3) < 1e-9 and abs(m["f1"] - 2 / 3) < 1e-9


def teste_metricas_sem_positivos_nao_divide_por_zero():
    m = metricas_classificacao([0, 0], [0, 0])
    assert m["precisao"] == 0.0 and m["revocacao"] == 0.0 and m["f1"] == 0.0 and m["acuracia"] == 1.0


def teste_classificador_aprende_tarefa_simples_e_checkpoint_funciona():
    torch.manual_seed(0)
    # classe 1 = texto que começa com 'S'; classe 0 = começa com 'H' (fácil de aprender)
    reg = [(1, "S" + "abc"[i % 3] * 3) for i in range(24)] + [(0, "H" + "abc"[i % 3] * 3) for i in range(24)]
    ds = SpamDataset(reg, TOK, max_length=8, pad_token_id=PAD)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    m = GPTModel(cfg_mini())
    preparar_para_classificacao(m, 2, 1)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    h = treinar_classificador(m, loader, loader, opt, DEV, num_epochs=15, eval_freq=100, verbose=False)
    acc = calc_accuracy_loader(loader, m, DEV)
    assert acc >= 0.95, acc
    assert len(h["epoca"]) == 15 and h["train_acc"][-1] >= h["train_acc"][0]
    # checkpoint: salvar e recarregar dá as mesmas previsões
    with tempfile.TemporaryDirectory() as d:
        salvar_classificador(Path(d) / "c.pt", m, cfg_mini(), 2, 8)
        m2, meta = carregar_classificador(Path(d) / "c.pt")
        x = torch.stack([ds[i][0] for i in range(4)])
        assert torch.allclose(m.eval()(x), m2(x), atol=1e-6) and meta["max_length"] == 8
    c, rot, p = classificar_texto("Saaa", m, TOK, DEV, 8, pad_token_id=PAD)
    assert c in (0, 1) and rot in ("spam", "não spam") and 0.0 <= p <= 1.0


# ------------------------------- Entregável 5: instruction FT -------------------------------
EX1 = {"instruction": "Say hi.", "input": "", "output": "Hi!"}
EX2 = {"instruction": "Rewrite.", "input": "The cat sat.", "output": "A cat was sitting there."}


def teste_formato_alpaca():
    sem = formatar_entrada_alpaca(EX1)
    com = formatar_entrada_alpaca(EX2)
    assert "### Instruction:\nSay hi." in sem and "### Input:" not in sem
    assert "### Input:\nThe cat sat." in com
    assert formatar_exemplo_completo(EX2).endswith("### Response:\nA cat was sitting there.")
    assert not formatar_entrada_alpaca(EX2).endswith("sitting there.")   # resposta fora da entrada


def teste_divisao_85_5_10():
    dados = [{"instruction": str(i), "input": "", "output": "x"} for i in range(100)]
    tr, va, te = dividir_instrucoes(dados, seed=1)
    assert (len(tr), len(va), len(te)) == (85, 5, 10)


def teste_collate_formas_deslocamento_e_mascara_de_padding():
    ds = InstructionDataset([EX1, EX2], TOK)
    lote = Collate(pad_token_id=PAD)([ds[0], ds[1]])
    x, y = lote
    assert x.shape == y.shape and x.shape[0] == 2
    # alvo = entrada deslocada em 1 nas posições reais
    ids0 = ds[0][0]
    assert x[0, :len(ids0)].tolist() == ids0
    assert y[0, :len(ids0) - 1].tolist() == ids0[1:]
    # o 1º <|endoftext|> é mantido como alvo (modelo aprende a parar); o resto do padding vira -100
    assert y[0, len(ids0) - 1].item() == PAD
    assert (y[0, len(ids0):] == IGNORE_INDEX).all()
    # o exemplo mais longo não tem -100
    assert not (y[1] == IGNORE_INDEX).any()


def teste_collate_mascarar_instrucao_e_truncar():
    ds = InstructionDataset([EX2], TOK)
    ids, n_prompt = ds[0]
    _, y = Collate(pad_token_id=PAD, mascarar_instrucao=True)([ds[0]])
    assert (y[0, :n_prompt - 1] == IGNORE_INDEX).all()                  # prompt não entra na loss
    assert (y[0, n_prompt - 1:] != IGNORE_INDEX).all()                  # resposta (+ eos) entra
    x2, y2 = Collate(pad_token_id=PAD, max_len=10)([ds[0]])
    assert x2.shape[1] == 10 and y2.shape[1] == 10


def teste_cross_entropy_ignora_menos_100():
    import torch.nn.functional as F
    logits = torch.randn(4, 10)
    alvo = torch.tensor([1, 2, IGNORE_INDEX, IGNORE_INDEX])
    assert torch.allclose(F.cross_entropy(logits, alvo), F.cross_entropy(logits[:2], alvo[:2]))


def teste_instruction_finetuning_reduz_loss_e_gera_resposta():
    from loss import calc_loss_batch
    from torch.utils.data import DataLoader
    torch.manual_seed(0)
    ds = InstructionDataset([EX1, EX2] * 4, TOK)
    loader = DataLoader(ds, batch_size=4, collate_fn=Collate(pad_token_id=PAD))
    m = GPTModel(cfg_mini(context_length=256))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x, y = next(iter(loader))
    antes = calc_loss_batch(x, y, m, DEV).item()
    for _ in range(40):
        for x, y in loader:
            opt.zero_grad(); calc_loss_batch(x, y, m, DEV).backward(); opt.step()
    depois = calc_loss_batch(x, y, m, DEV).item()
    assert depois < antes * 0.5, (antes, depois)
    resp = gerar_resposta(m, EX1, TOK, DEV, max_new_tokens=8)
    assert isinstance(resp, str)


# ----------------------------------- avaliação de respostas -----------------------------------
def teste_f1_de_palavras():
    assert f1_palavras("the cat sat", "the cat sat") == 1.0
    assert f1_palavras("dog", "cat") == 0.0
    assert abs(f1_palavras("the cat", "the cat sat") - 0.8) < 1e-9       # P=1, R=2/3 -> F1=0.8
    assert acerto_exato("The CAT sat!", "the cat sat")


def teste_avaliar_sobreposicao():
    r = avaliar_sobreposicao([{"output": "a b", "model_response": "a b"}, {"output": "a b", "model_response": "c"}])
    assert r["n"] == 2 and r["f1_medio"] == 0.5 and r["acerto_exato"] == 0.5


if __name__ == "__main__":
    testes = [(n, f) for n, f in sorted(globals().items()) if n.startswith("teste_")]
    falhas = 0
    for nome, fn in testes:
        try:
            fn()
            print(f"  OK   {nome}")
        except Exception as e:  # noqa: BLE001
            falhas += 1
            print(f"  FALHA {nome}: {type(e).__name__}: {e}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram")
    sys.exit(1 if falhas else 0)
