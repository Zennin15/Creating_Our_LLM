"""
Avaliação do modelo de classificação (Entregável 4 da Sprint 6).

Carrega o classificador salvo por finetune_classifier.py, refaz EXATAMENTE a mesma divisão
de dados (mesmo --dados e mesma seed guardada no checkpoint) e avalia no conjunto de TESTE,
que não participou do treino. Mostra acurácia, precisão, revocação, F1, matriz de confusão
e as mensagens que o modelo errou (base da análise de resultados).

Como rodar (a partir da RAIZ do repositório):
    python Codes/SPRINT_6/evaluate_classifier.py --dados caminho/SMSSpamCollection
    python Codes/SPRINT_6/evaluate_classifier.py --dados ... --texto "You won a prize, call now!"
"""

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

RAIZ = Path(__file__).resolve().parents[2]
for sprint in ("SPRINT_2", "SPRINT_3", "SPRINT_4", "SPRINT_5", "SPRINT_6"):
    sys.path.insert(0, str(RAIZ / "Codes" / sprint))

from classification import (  # noqa: E402
    SpamDataset, balancear, carregar_classificador, classificar_texto, dividir,
    ler_dataset_spam, metricas_classificacao, prever_loader)
from finetune_classifier import escolher_dispositivo, formatar_metricas  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Avalia o classificador de spam salvo")
    ap.add_argument("--dados", required=True)
    ap.add_argument("--checkpoint", default=str(RAIZ / "Experiments" / "results" / "sprint6" / "classificacao" / "classificador.pt"))
    ap.add_argument("--texto", default=None, help="classifica um texto avulso e sai")
    ap.add_argument("--mostrar-erros", type=int, default=10)
    args = ap.parse_args()

    import tiktoken
    tokenizer = tiktoken.get_encoding("gpt2")
    device = escolher_dispositivo()
    model, meta = carregar_classificador(args.checkpoint, device)
    max_len = meta["max_length"]

    if args.texto:
        _, rot, ps = classificar_texto(args.texto, model, tokenizer, device, max_len)
        print(f"{rot} (P(spam) = {ps:.3f})")
        return

    tc = meta["train_config"]
    seed = tc.get("seed", 123)
    registros = balancear(ler_dataset_spam(args.dados), seed)
    if tc.get("limite"):
        registros = registros[:tc["limite"]]
    _, _, teste = dividir(registros, 0.7, 0.1, seed)

    loader = DataLoader(SpamDataset(teste, tokenizer, max_len), batch_size=16)
    verdade, previsto = prever_loader(loader, model, device)
    m = metricas_classificacao(verdade, previsto)
    print(formatar_metricas("Conjunto de TESTE (não visto no treino)", m))

    erros = [(r[1], v, p) for r, v, p in zip(teste, verdade, previsto) if v != p]
    print(f"\n{len(erros)} erros em {len(verdade)} mensagens. Primeiros {min(args.mostrar_erros, len(erros))}:")
    for txt, v, p in erros[:args.mostrar_erros]:
        print(f"  real={'spam' if v else 'ham ':<4} previsto={'spam' if p else 'ham':<4} | {txt[:110]}")


if __name__ == "__main__":
    main()
