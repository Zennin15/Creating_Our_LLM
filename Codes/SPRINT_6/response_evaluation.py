"""
Avaliação de respostas (Response Evaluation) — Capítulo 7, seção 7.7/7.8.

Avaliar um modelo que segue instruções é mais difícil que avaliar um classificador:
não existe uma única resposta certa ("The mouse was chased by the cat." e "The cat chased
by the mouse" ... qual é melhor?). Usamos três visões complementares:

  1. LOSS / PERPLEXITY no conjunto de teste (calculadas em finetune_instruction.py):
     quão bem o modelo prevê o texto de referência, token a token. Objetiva, mas não mede
     "qualidade" da resposta gerada.
  2. SOBREPOSIÇÃO COM A REFERÊNCIA (aqui): F1 de palavras e acerto exato entre a resposta
     gerada e a esperada. Simples, reprodutível, sem internet; penaliza paráfrases boas.
  3. MODELO-JUIZ (opcional, aqui): um LLM maior (ex.: Llama 3 rodando localmente no
     Ollama) dá uma nota de 0 a 100 comparando a resposta do nosso modelo com a esperada.
     É o método do livro. Exige o Ollama instalado (https://ollama.com) com `ollama pull llama3`.
"""

import json
import re
import urllib.error
import urllib.request
from collections import Counter

from instruction import formatar_entrada_alpaca


def _palavras(texto):
    return re.findall(r"\w+", texto.lower())


def f1_palavras(previsto, referencia):
    """F1 entre os conjuntos (multiconjuntos) de palavras da resposta gerada e da esperada."""
    p, r = Counter(_palavras(previsto)), Counter(_palavras(referencia))
    comum = sum((p & r).values())
    if comum == 0:
        return 0.0
    prec, rev = comum / sum(p.values()), comum / sum(r.values())
    return 2 * prec * rev / (prec + rev)


def acerto_exato(previsto, referencia):
    return _palavras(previsto) == _palavras(referencia)


def avaliar_sobreposicao(registros):
    """registros: lista de dicts com 'output' (esperado) e 'model_response' (gerado)."""
    if not registros:
        return {"n": 0, "f1_medio": float("nan"), "acerto_exato": float("nan"), "tamanho_medio_resposta": float("nan")}
    f1s = [f1_palavras(r["model_response"], r["output"]) for r in registros]
    em = [acerto_exato(r["model_response"], r["output"]) for r in registros]
    return {"n": len(registros), "f1_medio": sum(f1s) / len(f1s), "acerto_exato": sum(em) / len(em),
            "tamanho_medio_resposta": sum(len(_palavras(r["model_response"])) for r in registros) / len(registros)}


def _perguntar_ollama(prompt, modelo, url):
    corpo = json.dumps({"model": modelo, "stream": False,
                        "messages": [{"role": "user", "content": prompt}],
                        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048}}).encode("utf-8")
    req = urllib.request.Request(url, data=corpo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]


def julgar_com_ollama(registros, modelo="llama3", url="http://localhost:11434/api/chat"):
    """
    Pede a um LLM local uma nota (0-100) para cada resposta. Devolve (lista de notas, média).
    Se o Ollama não estiver no ar, devolve ([], None) com um aviso — o resto da avaliação segue.
    """
    notas = []
    for r in registros:
        prompt = (f"Given the input `{formatar_entrada_alpaca(r)}` and correct output `{r['output']}`, "
                  f"score the model response `{r['model_response']}` on a scale from 0 to 100, "
                  f"where 100 is the best score. Respond with the integer number only.")
        try:
            resposta = _perguntar_ollama(prompt, modelo, url)
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            print(f"[aviso] Ollama indisponível ({e}). Pulando a avaliação por modelo-juiz.")
            return [], None
        achou = re.search(r"\d+", resposta)
        if achou:
            notas.append(min(int(achou.group()), 100))
    return notas, (sum(notas) / len(notas) if notas else None)


if __name__ == "__main__":
    exemplo = [{"instruction": "Rewrite in passive voice.", "input": "The cat chased the mouse.",
                "output": "The mouse was chased by the cat.", "model_response": "The mouse was chased by a cat."}]
    print(avaliar_sobreposicao(exemplo))
