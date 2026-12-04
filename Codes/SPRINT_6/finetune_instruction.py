"""
Instruction fine-tuning do GPT-2 pré-treinado (Entregável 5 da Sprint 6; Capítulo 7).

O que o script faz, em ordem:
  1. lê o dataset de instruções (--dados, JSON) e divide em treino 85% / validação 5% / teste 10%;
  2. carrega o GPT-2 pré-treinado no nosso GPTModel (load_pretrained.py);
  3. mede o "ANTES": loss no teste e respostas do modelo SEM ajuste para alguns exemplos de teste;
  4. treina com a MESMA rotina da Sprint 5 (train.treinar_modelo): o que muda são os dados/lotes;
  5. mede o "DEPOIS": loss/perplexity no teste, respostas geradas e avaliação das respostas
     (sobreposição com a referência; e, se --ollama, nota de um modelo-juiz);
  6. salva checkpoint, curvas, respostas e métricas em Experiments/results/sprint6/instrucoes/.

Como rodar (a partir da RAIZ do repositório):
    python Codes/SPRINT_6/finetune_instruction.py --dados caminho/instruction-data.json
    python Codes/SPRINT_6/finetune_instruction.py --dados ... --modelo gpt2-medium --epochs 2
    python Codes/SPRINT_6/finetune_instruction.py --dados ... --ollama llama3     # modelo-juiz
    python Codes/SPRINT_6/finetune_instruction.py --dados ... --limite 40 --epochs 1 --n-respostas 3   # teste rápido
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[2]
for sprint in ("SPRINT_2", "SPRINT_3", "SPRINT_4", "SPRINT_5", "SPRINT_6"):
    sys.path.insert(0, str(RAIZ / "Codes" / sprint))

from checkpoint import salvar_checkpoint  # noqa: E402  (Sprint 5)
from instruction import (  # noqa: E402
    Collate, InstructionDataset, carregar_instrucoes, dividir_instrucoes,
    formatar_entrada_alpaca, gerar_resposta)
from load_pretrained import TAMANHOS_GPT2, criar_gpt_pretreinado  # noqa: E402
from loss import calc_loss_loader, perplexity  # noqa: E402  (Sprint 5)
from response_evaluation import avaliar_sobreposicao, julgar_com_ollama  # noqa: E402
from train import (escolher_dispositivo, novo_otimizador, plotar_perdas,  # noqa: E402
                   salvar_historico_csv, treinar_modelo)


def gerar_para_lista(model, entradas, tokenizer, device, max_new_tokens):
    saida = []
    for i, e in enumerate(entradas, 1):
        print(f"  gerando resposta {i}/{len(entradas)}...", end="\r")
        saida.append({**e, "model_response": gerar_resposta(model, e, tokenizer, device, max_new_tokens)})
    print(" " * 40, end="\r")
    return saida


def main():
    ap = argparse.ArgumentParser(description="Instruction fine-tuning do GPT-2")
    ap.add_argument("--dados", required=True, help="JSON com a lista de {instruction, input, output}")
    ap.add_argument("--modelo", default="gpt2-small", choices=list(TAMANHOS_GPT2))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=1024, help="trunca exemplos maiores que isso")
    ap.add_argument("--mascarar-instrucao", action="store_true", help="loss só sobre a resposta")
    ap.add_argument("--eval-freq", type=int, default=5)
    ap.add_argument("--eval-iter", type=int, default=5)
    ap.add_argument("--n-respostas", type=int, default=20, help="nº de exemplos de teste para gerar respostas")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--ollama", default=None, help="nome do modelo-juiz no Ollama (ex.: llama3)")
    ap.add_argument("--limite", type=int, default=None, help="usa só N exemplos (teste rápido)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--saida", default=str(RAIZ / "Experiments" / "results" / "sprint6" / "instrucoes"))
    args = ap.parse_args()

    import tiktoken
    tokenizer = tiktoken.get_encoding("gpt2")
    device = escolher_dispositivo()
    torch.manual_seed(args.seed)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    # 1. Dados ---------------------------------------------------------------
    dados = carregar_instrucoes(args.dados)
    if args.limite:
        dados = dados[:args.limite]
    treino, val, teste = dividir_instrucoes(dados, 0.85, 0.05, args.seed)
    print(f"Exemplos: {len(dados)} | treino {len(treino)} | validação {len(val)} | teste {len(teste)}")
    print("\nExemplo formatado (entrada que o modelo recebe):\n" + "-" * 60)
    print(formatar_entrada_alpaca(treino[0]) + "\n\n### Response:\n" + treino[0]["output"] + "\n" + "-" * 60)

    collate = Collate(max_len=args.max_length, mascarar_instrucao=args.mascarar_instrucao)
    g = torch.Generator().manual_seed(args.seed)
    loader = partial(DataLoader, batch_size=args.batch_size, collate_fn=collate)
    train_loader = loader(InstructionDataset(treino, tokenizer), shuffle=True, drop_last=True, generator=g)
    val_loader = loader(InstructionDataset(val, tokenizer))
    test_loader = loader(InstructionDataset(teste, tokenizer))

    # 2. Modelo pré-treinado --------------------------------------------------------
    model, cfg = criar_gpt_pretreinado(args.modelo, context_length=1024, device=device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\nDispositivo: {device} | modelo: {args.modelo} | parâmetros: {n_par:,} (todos treináveis)")

    # 3. ANTES ------------------------------------------------------------------------
    loss_antes = calc_loss_loader(test_loader, model, device)
    print(f"ANTES  | loss teste {loss_antes:.3f} (perplexity {perplexity(loss_antes):.1f})")
    amostra = teste[:args.n_respostas]
    resp_antes = gerar_para_lista(model, amostra, tokenizer, device, args.max_new_tokens)

    # 4. Treino ------------------------------------------------------------------------
    optimizer = novo_otimizador(model, args.lr, args.weight_decay)
    start_context = formatar_entrada_alpaca(val[0]) + "\n\n### Response:\n"
    h = treinar_modelo(model, train_loader, val_loader, optimizer, device, args.epochs,
                       args.eval_freq, args.eval_iter, tokenizer, start_context)

    # 5. DEPOIS --------------------------------------------------------------------------
    loss_depois = calc_loss_loader(test_loader, model, device)
    print(f"\nDEPOIS | loss teste {loss_depois:.3f} (perplexity {perplexity(loss_depois):.1f}) | "
          f"tempo de treino {h['segundos']:.0f} s")
    resp_depois = gerar_para_lista(model, amostra, tokenizer, device, args.max_new_tokens)
    sob_antes, sob_depois = avaliar_sobreposicao(resp_antes), avaliar_sobreposicao(resp_depois)
    print(f"Sobreposição com a referência (F1 de palavras) | antes {sob_antes['f1_medio']:.3f} | depois {sob_depois['f1_medio']:.3f}")

    nota_antes = nota_depois = None
    if args.ollama:
        print(f"Avaliando respostas com o modelo-juiz '{args.ollama}'...")
        _, nota_antes = julgar_com_ollama(resp_antes, args.ollama)
        _, nota_depois = julgar_com_ollama(resp_depois, args.ollama)
        if nota_depois is not None:
            print(f"Nota média do juiz (0-100) | antes {nota_antes:.1f} | depois {nota_depois:.1f}")

    # 6. Salvar ------------------------------------------------------------------------------
    cfg_treino = {k: v for k, v in vars(args).items() if k != "saida"}
    salvar_checkpoint(saida / "checkpoint.pt", model, optimizer, cfg, cfg_treino, h,
                      extra={"loss_teste_antes": loss_antes, "loss_teste_depois": loss_depois})
    salvar_historico_csv(h, saida / "perdas.csv")
    plotar_perdas(h, saida / "perdas.png", "Instruction fine-tuning: loss de treino e validação")
    (saida / "respostas_teste.json").write_text(json.dumps(
        [{**d, "resposta_antes": a["model_response"]} for d, a in zip(resp_depois, resp_antes)],
        indent=2, ensure_ascii=False), encoding="utf-8")

    blocos = []
    for d, a in list(zip(resp_depois, resp_antes))[:5]:
        blocos.append(f"INSTRUÇÃO: {d['instruction']}\nENTRADA : {d['input'] or '(vazia)'}\n"
                      f"ESPERADO: {d['output']}\nANTES   : {a['model_response']}\nDEPOIS  : {d['model_response']}")
    (saida / "comparacao_antes_depois.txt").write_text(("\n" + "=" * 70 + "\n").join(blocos), encoding="utf-8")

    metricas = {"config": cfg_treino, "n_exemplos": {"treino": len(treino), "validacao": len(val), "teste": len(teste)},
                "loss_teste": {"antes": loss_antes, "depois": loss_depois},
                "perplexity_teste": {"antes": perplexity(loss_antes), "depois": perplexity(loss_depois)},
                "sobreposicao": {"antes": sob_antes, "depois": sob_depois},
                "nota_juiz": {"antes": nota_antes, "depois": nota_depois}, "segundos_treino": h["segundos"]}
    (saida / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    (saida / "resumo_metricas.txt").write_text("\n".join([
        f"Loss no teste        | antes {loss_antes:.3f} (ppl {perplexity(loss_antes):.1f}) | depois {loss_depois:.3f} (ppl {perplexity(loss_depois):.1f})",
        f"F1 de palavras       | antes {sob_antes['f1_medio']:.3f} | depois {sob_depois['f1_medio']:.3f}   (n={sob_depois['n']} respostas)",
        f"Acerto exato         | antes {sob_antes['acerto_exato']:.1%} | depois {sob_depois['acerto_exato']:.1%}",
        f"Nota do juiz (0-100) | antes {nota_antes} | depois {nota_depois}"]), encoding="utf-8")
    print(f"\nArquivos salvos em {saida}")


if __name__ == "__main__":
    main()
