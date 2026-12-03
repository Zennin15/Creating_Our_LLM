"""
Carregamento de pesos pré-treinados do GPT-2 — Capítulo 5, seção 5.5.

Até a Sprint 5 treinamos NOSSO GPT do zero (pesos aleatórios + the-verdict.txt).
Aqui fazemos o contrário: pegamos os pesos que a OpenAI já treinou (GPT-2) e os
COPIAMOS, tensor por tensor, para dentro da arquitetura que NÓS implementamos
(GPTModel, Sprint 4). Se a arquitetura estiver igual à do GPT-2, o nosso modelo
passa a se comportar exatamente como o GPT-2 original.

Fonte dos pesos: biblioteca `transformers` (Hugging Face) -> pip install transformers
(só é usada para BAIXAR os pesos; o modelo que roda é o nosso GPTModel).

Mapa entre os nomes do GPT-2 (Hugging Face) e os componentes do nosso GPTModel:

    GPT-2 (Hugging Face)            ->  nosso GPTModel
    -----------------------------------------------------------------------
    wte.weight                      ->  tok_emb.weight          (embedding de tokens)
    wpe.weight                      ->  pos_emb.weight          (embedding de posição)
    h.{i}.ln_1.weight / .bias       ->  trf_blocks[i].norm1.scale / .shift
    h.{i}.attn.c_attn.weight/.bias  ->  trf_blocks[i].att.W_query / W_key / W_value
                                        (Q, K e V vêm JUNTOS: separar em 3 partes)
    h.{i}.attn.c_proj.weight/.bias  ->  trf_blocks[i].att.out_proj
    h.{i}.ln_2.weight / .bias       ->  trf_blocks[i].norm2.scale / .shift
    h.{i}.mlp.c_fc.weight/.bias     ->  trf_blocks[i].ff.layers[0]   (emb -> 4*emb)
    h.{i}.mlp.c_proj.weight/.bias   ->  trf_blocks[i].ff.layers[2]   (4*emb -> emb)
    ln_f.weight / .bias             ->  final_norm.scale / .shift
    wte.weight (reaproveitado)      ->  out_head.weight         (weight tying)

Três detalhes que fazem o carregamento dar errado se ignorados:
  1. TRANSPOSIÇÃO: o GPT-2 usa camadas `Conv1D`, que guardam o peso como
     (entrada, saída). O nn.Linear guarda (saída, entrada). Por isso o `.T`.
  2. Q/K/V JUNTOS: c_attn tem formato (emb, 3*emb); dividimos em 3 blocos de emb.
  3. BIAS EM Q/K/V: o GPT-2 original TEM bias em Q, K e V. Então o modelo precisa
     ser criado com qkv_bias=True (na Sprint 4 o padrão era False).
  4. WEIGHT TYING: o GPT-2 reaproveita a matriz wte na camada de saída. O nosso
     out_head tem pesos próprios (Sprint 4), então só COPIAMOS wte para dentro dele.

Como rodar (a partir da RAIZ do repositório):
    python Codes/SPRINT_6/load_pretrained.py                       # GPT-2 small (124M)
    python Codes/SPRINT_6/load_pretrained.py --modelo gpt2-medium  # 355M
    python Codes/SPRINT_6/load_pretrained.py --prompt "Every effort moves you" --temperature 0.8 --top-k 25
"""

import argparse
import sys
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[2]
for sprint in ("SPRINT_2", "SPRINT_3", "SPRINT_4", "SPRINT_5", "SPRINT_6"):
    sys.path.insert(0, str(RAIZ / "Codes" / sprint))

from gpt_model import GPTModel, GPT_CONFIG_124M  # noqa: E402  (Sprint 4)
from generate import generate, text_to_token_ids, token_ids_to_text  # noqa: E402  (Sprint 4)

# Tamanhos do GPT-2 publicados pela OpenAI: nome -> (emb_dim, n_layers, n_heads, nome no Hugging Face)
TAMANHOS_GPT2 = {
    "gpt2-small":  {"emb_dim": 768,  "n_layers": 12, "n_heads": 12, "hf": "gpt2"},
    "gpt2-medium": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16, "hf": "gpt2-medium"},
    "gpt2-large":  {"emb_dim": 1280, "n_layers": 36, "n_heads": 20, "hf": "gpt2-large"},
    "gpt2-xl":     {"emb_dim": 1600, "n_layers": 48, "n_heads": 25, "hf": "gpt2-xl"},
}


def montar_config(nome="gpt2-small", context_length=1024, drop_rate=0.0):
    """
    Configuração do GPTModel compatível com o GPT-2 `nome`.
    qkv_bias=True é OBRIGATÓRIO (o GPT-2 original tem bias em Q, K, V).
    context_length=1024 é o tamanho dos pesos de posição do GPT-2; pode-se usar
    menos (cortamos os pesos de posição), mas nunca mais.
    """
    if nome not in TAMANHOS_GPT2:
        raise ValueError(f"Modelo desconhecido: {nome}. Opções: {list(TAMANHOS_GPT2)}")
    t = TAMANHOS_GPT2[nome]
    return {**GPT_CONFIG_124M, "emb_dim": t["emb_dim"], "n_layers": t["n_layers"],
            "n_heads": t["n_heads"], "context_length": context_length,
            "drop_rate": drop_rate, "qkv_bias": True}


def _atribuir(parametro_atual, novo_tensor, nome=""):
    """
    Substitui um parâmetro por um novo tensor, conferindo o formato.
    Se os formatos forem diferentes, a arquitetura NÃO é a do GPT-2 (ou a
    transposição/divisão está errada): melhor falhar alto do que gerar lixo.
    """
    if parametro_atual.shape != novo_tensor.shape:
        raise ValueError(f"Formato incompatível em '{nome}': modelo {tuple(parametro_atual.shape)} "
                         f"vs pesos {tuple(novo_tensor.shape)}")
    return torch.nn.Parameter(novo_tensor.detach().clone().to(parametro_atual.dtype))


def _normalizar_chaves(state_dict):
    """GPT2LMHeadModel prefixa as chaves com 'transformer.'; GPT2Model não. Tiramos o prefixo."""
    return {(k[len("transformer."):] if k.startswith("transformer.") else k): v
            for k, v in state_dict.items()}


def carregar_pesos_no_gpt(gpt, state_dict_gpt2):
    """
    Copia os pesos de um state_dict do GPT-2 (formato Hugging Face) para o nosso GPTModel.
    Modifica `gpt` no lugar. Devolve o próprio `gpt`.
    """
    sd = _normalizar_chaves(state_dict_gpt2)
    emb = gpt.tok_emb.weight.shape[1]
    ctx = gpt.pos_emb.weight.shape[0]

    # --- Embeddings -----------------------------------------------------------
    gpt.tok_emb.weight = _atribuir(gpt.tok_emb.weight, sd["wte.weight"], "wte")
    # Se o modelo usa contexto menor que 1024, usamos só as primeiras posições.
    gpt.pos_emb.weight = _atribuir(gpt.pos_emb.weight, sd["wpe.weight"][:ctx], "wpe")

    # --- Blocos Transformer ---------------------------------------------------
    for i, bloco in enumerate(gpt.trf_blocks):
        p = f"h.{i}."

        # Atenção. c_attn: peso (emb, 3*emb) = [Q | K | V] lado a lado, transposto.
        q_w, k_w, v_w = torch.split(sd[p + "attn.c_attn.weight"], emb, dim=-1)
        bloco.att.W_query.weight = _atribuir(bloco.att.W_query.weight, q_w.T, p + "W_query")
        bloco.att.W_key.weight = _atribuir(bloco.att.W_key.weight, k_w.T, p + "W_key")
        bloco.att.W_value.weight = _atribuir(bloco.att.W_value.weight, v_w.T, p + "W_value")

        q_b, k_b, v_b = torch.split(sd[p + "attn.c_attn.bias"], emb, dim=-1)
        bloco.att.W_query.bias = _atribuir(bloco.att.W_query.bias, q_b, p + "bias_q")
        bloco.att.W_key.bias = _atribuir(bloco.att.W_key.bias, k_b, p + "bias_k")
        bloco.att.W_value.bias = _atribuir(bloco.att.W_value.bias, v_b, p + "bias_v")

        bloco.att.out_proj.weight = _atribuir(bloco.att.out_proj.weight,
                                              sd[p + "attn.c_proj.weight"].T, p + "out_proj")
        bloco.att.out_proj.bias = _atribuir(bloco.att.out_proj.bias,
                                            sd[p + "attn.c_proj.bias"], p + "out_proj.bias")

        # FeedForward: layers = [Linear, GELU, Linear] -> índices 0 e 2
        bloco.ff.layers[0].weight = _atribuir(bloco.ff.layers[0].weight,
                                              sd[p + "mlp.c_fc.weight"].T, p + "ff0")
        bloco.ff.layers[0].bias = _atribuir(bloco.ff.layers[0].bias,
                                            sd[p + "mlp.c_fc.bias"], p + "ff0.bias")
        bloco.ff.layers[2].weight = _atribuir(bloco.ff.layers[2].weight,
                                              sd[p + "mlp.c_proj.weight"].T, p + "ff2")
        bloco.ff.layers[2].bias = _atribuir(bloco.ff.layers[2].bias,
                                            sd[p + "mlp.c_proj.bias"], p + "ff2.bias")

        # LayerNorms (scale = gamma = weight; shift = beta = bias)
        bloco.norm1.scale = _atribuir(bloco.norm1.scale, sd[p + "ln_1.weight"], p + "ln1")
        bloco.norm1.shift = _atribuir(bloco.norm1.shift, sd[p + "ln_1.bias"], p + "ln1.bias")
        bloco.norm2.scale = _atribuir(bloco.norm2.scale, sd[p + "ln_2.weight"], p + "ln2")
        bloco.norm2.shift = _atribuir(bloco.norm2.shift, sd[p + "ln_2.bias"], p + "ln2.bias")

    # --- Normalização final e camada de saída ---------------------------------
    gpt.final_norm.scale = _atribuir(gpt.final_norm.scale, sd["ln_f.weight"], "ln_f")
    gpt.final_norm.shift = _atribuir(gpt.final_norm.shift, sd["ln_f.bias"], "ln_f.bias")
    # Weight tying: o GPT-2 usa a MESMA matriz do embedding de tokens na saída.
    gpt.out_head.weight = _atribuir(gpt.out_head.weight, sd["wte.weight"], "out_head")
    return gpt


def criar_gpt_pretreinado(nome="gpt2-small", context_length=1024, device="cpu"):
    """
    Baixa o GPT-2 `nome` (1ª vez; depois fica em cache), cria o NOSSO GPTModel com a
    configuração equivalente e copia os pesos. Devolve (model em modo eval, config).
    """
    try:
        from transformers import GPT2Model
    except ImportError as e:  # mensagem útil para quem não instalou
        raise ImportError("Instale com: pip install transformers") from e

    cfg = montar_config(nome, context_length)
    hf = GPT2Model.from_pretrained(TAMANHOS_GPT2[nome]["hf"])
    model = GPTModel(cfg)
    carregar_pesos_no_gpt(model, hf.state_dict())
    del hf
    return model.to(device).eval(), cfg


# ----------------------------------------------------------------------------
# Demonstração: pesos aleatórios x pesos pré-treinados (parte do Entregável 2)
# ----------------------------------------------------------------------------
def comparar_aleatorio_x_pretreinado(nome, prompt, max_new_tokens, temperature, top_k,
                                     texto_avaliacao, seed, device):
    """Gera texto e mede loss/perplexity nos dois modelos. Devolve um dicionário."""
    import tiktoken
    from torch.utils.data import DataLoader
    from data_loader import GPTDatasetV1          # Sprint 2
    from loss import calc_loss_loader, perplexity  # Sprint 5

    tokenizer = tiktoken.get_encoding("gpt2")
    ctx = 256  # janelas de 256 tokens (como na Sprint 5) -> rápido em CPU

    torch.manual_seed(seed)
    cfg = montar_config(nome, context_length=1024)
    aleatorio = GPTModel(cfg).to(device).eval()             # pesos aleatórios
    pretreinado, _ = criar_gpt_pretreinado(nome, 1024, device)  # pesos do GPT-2

    resultado = {}
    ds = GPTDatasetV1(texto_avaliacao, tokenizer, ctx, ctx)
    loader = DataLoader(ds, batch_size=2, shuffle=False, drop_last=False)
    for rotulo, m in (("aleatorio", aleatorio), ("pretreinado", pretreinado)):
        torch.manual_seed(seed)
        ids = text_to_token_ids(prompt, tokenizer).to(device)
        saida = generate(m, ids, max_new_tokens, m.context_length,
                         temperature=temperature, top_k=top_k)
        with torch.no_grad():
            loss = calc_loss_loader(loader, m, device)
        resultado[rotulo] = {"texto": token_ids_to_text(saida, tokenizer).replace("\n", " "),
                             "loss": loss, "perplexity": perplexity(loss)}
    resultado["n_janelas_avaliadas"] = len(ds)
    return resultado


def main():
    ap = argparse.ArgumentParser(description="Carrega o GPT-2 pré-treinado no nosso GPTModel")
    ap.add_argument("--modelo", default="gpt2-small", choices=list(TAMANHOS_GPT2))
    ap.add_argument("--prompt", default="Every effort moves you")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--dados", default=str(RAIZ / "the-verdict.txt"),
                    help="texto usado para medir loss/perplexity dos dois modelos")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--saida", default=str(RAIZ / "Experiments" / "results" / "sprint6" / "pesos_pretreinados"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texto = Path(args.dados).read_text(encoding="utf-8")
    r = comparar_aleatorio_x_pretreinado(args.modelo, args.prompt, args.max_new_tokens,
                                         args.temperature, args.top_k, texto, args.seed, device)

    linhas = [f"Modelo: {args.modelo} | prompt: {args.prompt!r} | temperature={args.temperature} top_k={args.top_k}",
              f"Texto de avaliação: {Path(args.dados).name} ({r['n_janelas_avaliadas']} janelas de 256 tokens)", ""]
    for rotulo, titulo in (("aleatorio", "PESOS ALEATÓRIOS"), ("pretreinado", "PESOS PRÉ-TREINADOS (GPT-2)")):
        d = r[rotulo]
        linhas += [titulo, f"  loss {d['loss']:.3f} | perplexity {d['perplexity']:.1f}", f"  texto: {d['texto']}", ""]
    texto_saida = "\n".join(linhas)
    print(texto_saida)

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "comparacao.txt").write_text(texto_saida, encoding="utf-8")
    print(f"Salvo em {saida / 'comparacao.txt'}")


if __name__ == "__main__":
    main()
