# Frost Chat

Interface local e leve para **FrostWolfAI/Frost-Cyber-Mini-Uncensored-v1.1** (4B, Apache-2.0).
Sem dependências Python (só a biblioteca padrão). Tudo roda na sua máquina; a UI escuta apenas em `127.0.0.1`.

## Requisitos
1. **Python 3.8+**
2. **llama.cpp** recente (o modelo usa a arquitetura `spark2_5`, então builds antigas não servem):
   - Windows: `winget install llama.cpp`
   - macOS: `brew install llama.cpp`
   - Linux: baixe o release em https://github.com/ggml-org/llama.cpp/releases e ponha `llama-server` no PATH
     (ou descompacte dentro de `frost-chat/llama.cpp/`, que é detectado sozinho)

## Usar
```
python app.py
```
(ou `start.bat` no Windows / `./start.sh` no Linux e macOS)

Na primeira execução ele baixa o GGUF (Q8_0, ~4,4 GB, recomendado no card) e o `chat_template.jinja`
para `./models/`, sobe o `llama-server` e abre o navegador em http://127.0.0.1:7860.
O download é retomável: se cair, rode de novo.

## Opções úteis
| Opção | Para quê |
|---|---|
| `--quant Q4_K_M` | GGUF menor (Q4_K_M ~2,6 GB, Q6_K ~3,4 GB). Lista no repo `-GGUF` |
| `--ctx 32768` | Contexto em tokens (padrão 16384; mais contexto = mais RAM/VRAM) |
| `--ngl 0` | Só CPU (padrão 99 = tudo na GPU, se houver) |
| `--model caminho.gguf` | Usar um GGUF que você já tem |
| `--llama-server caminho` | Binário do llama-server fora do PATH |
| `--llama-url http://127.0.0.1:11434` | Usar um servidor OpenAI-compatível já rodando (Ollama, LM Studio, llama-server). Combine com `--model-name nome` |
| `--port 7860` | Porta da UI |

## Notas sobre o modelo (do model card)
- Mantenha o **raciocínio ligado** (padrão "Normal"); desligar degrada muito a qualidade.
- Temperatura 0.3 por padrão (card sugere 0.3–0.4 para uso agêntico). Não use penalidades de repetição/DRY.
- O texto de "pensando" aparece num bloco recolhível e **não** é reenviado ao modelo nas mensagens seguintes.

## Dados
Conversas e ajustes ficam no `localStorage` do navegador (nada sai da sua máquina).
Se o motor não subir, o log do `llama-server` aparece na faixa de status da própria UI.
