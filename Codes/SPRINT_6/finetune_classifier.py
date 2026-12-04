"""
Fine-tuning do GPT-2 pré-treinado para classificar SMS como spam / não spam
(Entregáveis 3 e 4 da Sprint 6; Capítulo 6).

O que o script faz, em ordem:
  1. lê a base (--dados), balanceia spam/ham e divide em treino 70% / validação 10% / teste 20%;
  2. carrega o GPT-2 pré-treinado no nosso GPTModel (load_pretrained.py);
  3. troca a camada de saída pela Classification Head e congela as camadas (classification.py);
  4. mede o "ANTES": desempenho no TESTE com a cabeça ainda aleatória (sem treino);
  5. treina (AdamW só nos parâmetros treináveis);
  6. mede o "DEPOIS" no TESTE (dados que NÃO participaram do treino);
  7. salva checkpoint, curvas, métricas e exemplos em Experiments/results/sprint6/classificacao/.

Como rodar (a partir da RAIZ do repositório):
    python Codes/SPRINT_6/finetune_classifier.py --dados caminho/SMSSpamCollection
    python Codes/SPRINT_6/finetune_classifier.py --dados caminho/spam.csv --epochs 3 --n-blocos 2
    python Codes/SPRINT_6/finetune_classifier.py --dados ... --limite 600 --epochs 1   # teste rápido
Veja todas as opções com --help.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[2]
for sprint in ("SPRINT_2", "SPRINT_3", "SPRINT_4", "SPRINT_5", "SPRINT_6"):
    sys.path.insert(0, str(RAIZ / "Codes" / sprint))

from classification import (  # noqa: E402
    SpamDataset, avaliar_loader, balancear, calc_accuracy_loader, classificar_texto,
    contar_parametros_treinaveis, dividir, ler_dataset_spam, preparar_para_classificacao,
    salvar_classificador, treinar_classificador)
from load_pretrained import TAMANHOS_GPT2, criar_gpt_pretreinado  # noqa: E402


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def formatar_metricas(titulo, m):
    return (f"{titulo}\n  acurácia {m['acuracia']:.2%} | precisão {m['precisao']:.2%} | "
            f"revocação {m['revocacao']:.2%} | F1 {m['f1']:.2%}\n"
            f"  matriz de confusão (spam = positivo): TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}  (n={m['n']})")


def plotar(h, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(h["passos"], h["train_loss"], label="treino")
    a1.plot(h["passos"], h["val_loss"], "--", label="validação")
    a1.set_xlabel("passos"); a1.set_ylabel("loss (cross-entropy)"); a1.set_title("Loss"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(h["epoca"], h["train_acc"], "o-", label="treino")
    a2.plot(h["epoca"], h["val_acc"], "o--", label="validação")
    a2.set_xlabel("época"); a2.set_ylabel("acurácia"); a2.set_title("Acurácia"); a2.legend(); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(caminho, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Fine-tuning do GPT-2 para classificação de spam")
    ap.add_argument("--dados", required=True, help="SMSSpamCollection (TSV) ou CSV da pasta do Moodle")
    ap.add_argument("--modelo", default="gpt2-small", choices=list(TAMANHOS_GPT2))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--n-blocos", type=int, default=1,
                    help="blocos Transformer treináveis (0 = só a cabeça, -1 = todos). Padrão: 1")
    ap.add_argument("--max-length", type=int, default=None, help="padrão: maior texto do treino (máx. 1024)")
    ap.add_argument("--eval-freq", type=int, default=50)
    ap.add_argument("--eval-iter", type=int, default=5)
    ap.add_argument("--limite", type=int, default=None, help="usa só N exemplos (teste rápido)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--saida", default=str(RAIZ / "Experiments" / "results" / "sprint6" / "classificacao"))
    args = ap.parse_args()

    import tiktoken
    tokenizer = tiktoken.get_encoding("gpt2")
    device = escolher_dispositivo()
    torch.manual_seed(args.seed)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    # 1. Dados ---------------------------------------------------------------
    bruto = ler_dataset_spam(args.dados)
    n_spam = sum(r[0] for r in bruto)
    print(f"Base lida: {len(bruto)} mensagens ({n_spam} spam / {len(bruto) - n_spam} não spam; "
          f"{n_spam / len(bruto):.1%} spam)")
    registros = balancear(bruto, args.seed)
    if args.limite:
        registros = registros[:args.limite]
    treino, val, teste = dividir(registros, 0.7, 0.1, args.seed)
    print(f"Após balancear: {len(registros)} | treino {len(treino)} | validação {len(val)} | teste {len(teste)}")

    ds_treino = SpamDataset(treino, tokenizer, args.max_length)
    max_len = min(ds_treino.max_length, 1024)
    if max_len != ds_treino.max_length:
        ds_treino = SpamDataset(treino, tokenizer, max_len)
    ds_val = SpamDataset(val, tokenizer, max_len)
    ds_teste = SpamDataset(teste, tokenizer, max_len)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(ds_treino, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size)
    test_loader = DataLoader(ds_teste, batch_size=args.batch_size)
    print(f"max_length = {max_len} tokens | lotes de treino: {len(train_loader)}")

    # 2-3. Modelo pré-treinado + cabeça + freezing -----------------------------
    model, cfg = criar_gpt_pretreinado(args.modelo, context_length=1024, device="cpu")
    preparar_para_classificacao(model, num_classes=2, n_blocos_treinaveis=args.n_blocos)
    model.to(device)
    p = contar_parametros_treinaveis(model)
    print(f"Dispositivo: {device} | parâmetros: {p['total']:,} | treináveis: {p['treinaveis']:,} "
          f"({p['treinaveis'] / p['total']:.1%}) | congelados: {p['congelados']:,}")

    # 4. ANTES do treino ------------------------------------------------------
    antes = avaliar_loader(test_loader, model, device)
    print("\n" + formatar_metricas("ANTES do fine-tuning (cabeça aleatória) — teste", antes))

    # 5. Treino ---------------------------------------------------------------
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    h = treinar_classificador(model, train_loader, val_loader, optimizer, device,
                              args.epochs, args.eval_freq, args.eval_iter)

    # 6. DEPOIS do treino (teste = dados que NÃO participaram do treino) ------
    depois = avaliar_loader(test_loader, model, device)
    acc_treino = calc_accuracy_loader(train_loader, model, device)
    acc_val = calc_accuracy_loader(val_loader, model, device)
    print("\n" + formatar_metricas("DEPOIS do fine-tuning — teste", depois))
    print(f"\nAcurácia final | treino {acc_treino:.2%} | validação {acc_val:.2%} | teste {depois['acuracia']:.2%} "
          f"| tempo de treino {h['segundos']:.0f} s")

    # 7. Salvar ------------------------------------------------------------------
    cfg_treino = {k: v for k, v in vars(args).items() if k != "saida"}
    salvar_classificador(saida / "classificador.pt", model, cfg, 2, max_len, cfg_treino,
                         extra={"antes": antes, "depois": depois})
    plotar(h, saida / "curvas.png")
    with open(saida / "perdas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["passo", "train_loss", "val_loss"])
        w.writerows(zip(h["passos"], [f"{x:.5f}" for x in h["train_loss"]], [f"{x:.5f}" for x in h["val_loss"]]))
    resumo = {"config": cfg_treino, "n_exemplos": {"treino": len(treino), "validacao": len(val), "teste": len(teste)},
              "max_length": max_len, "parametros": p, "antes": antes, "depois": depois,
              "acuracia": {"treino": acc_treino, "validacao": acc_val, "teste": depois["acuracia"]},
              "segundos_treino": h["segundos"]}
    (saida / "metricas.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    (saida / "resumo_metricas.txt").write_text(
        "\n\n".join([formatar_metricas("ANTES do fine-tuning (cabeça aleatória) — teste", antes),
                     formatar_metricas("DEPOIS do fine-tuning — teste", depois),
                     f"Acurácia: treino {acc_treino:.2%} | validação {acc_val:.2%} | teste {depois['acuracia']:.2%}",
                     f"Parâmetros: total {p['total']:,} | treináveis {p['treinaveis']:,} | n_blocos treináveis = {args.n_blocos}"]),
        encoding="utf-8")

    exemplos = ["Congratulations! You won a free prize, call 0900 123 456 now to claim your reward",
                "Hey, are we still meeting for lunch tomorrow?"]
    linhas = []
    for t in exemplos:
        _, rot, ps = classificar_texto(t, model, tokenizer, device, max_len)
        linhas.append(f"{rot:>9} (P(spam)={ps:.3f}) <- {t}")
    (saida / "exemplos.txt").write_text("\n".join(linhas), encoding="utf-8")
    print("\nExemplos:\n" + "\n".join(linhas))
    print(f"\nArquivos salvos em {saida}")


if __name__ == "__main__":
    main()
