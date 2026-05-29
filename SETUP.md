# 🚀 Guia Rápido de Setup - Lab 10

## 3 Passos para Começar

### 1° Passo - Instalar Dependências

```bash
# Windows/PowerShell
pip install -r requirements.txt

# Se houver problema com bitsandbytes, tente:
pip install bitsandbytes --no-deps
pip install numpy transformers torch
```

### 2° Passo - Executar o Notebook

```bash
# Opção A: Jupyter Notebook (clássico)
jupyter notebook Lab10_RAG_QLoRA_GPU_Optimization.ipynb

# Opção B: JupyterLab (recomendado)
jupyter lab Lab10_RAG_QLoRA_GPU_Optimization.ipynb

# Opção C: VS Code (direto no editor)
# Abra o arquivo .ipynb no VS Code
```

### 3° Passo - Executar Célula por Célula

- Clique em no **ícone de play** ou pressione `Shift+Enter` em cada célula
- Comece pela célula de **Imports e Verificação de GPU** (célula 2)
- Aguarde cada célula completar antes de prosseguir

---

## Problemas Comuns

### "CUDA out of memory"

**Solução**:
```python
# No início do notebook, force CPU:
device = "cpu"  # Mais lento, mas sempre funciona
```

### "ModuleNotFoundError: No module named 'transformers'"

**Solução**:
```bash
pip install --upgrade transformers
```

### "No module named 'flash_attn'"

**Solução**: Ignorar – o código ativa fallback automático. FlashAttention-2 é opcional.

### GPU detectada mas geração está muito lenta

**Causa**: GPU integrada compartilha memória com RAM. Soluções:
- Feche navegador, IDE pesada, etc.
- Reduza tamanho do contexto RAG no código
- Use CPU (mais previsível)

---

## Verificar Ambiente

Antes de executar, rode esta célula Python isolada:

```python
import torch
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
```

---

## Próximos Passos Após Executar

1. Copie o **parecer técnico** (Célula 9) para o README.md
2. Gere o gráfico **benchmark_comparison.png** (Célula 8)
3. Registre as métricas de benchmark em uma tabela
4. Commit & Push para GitHub com tag `v1.0`

---

## 🎓 Estrutura do Notebook

| Célula | Objetivo | Tempo Est. |
|--------|----------|-----------|
| 1-2 | Imports + GPU Check | 5s |
| 3-4 | Load Model QLoRA | 30-60s |
| 5-6 | RAG Context + Tokenize | 2s |
| 7 | Generation WITHOUT Cache (Baseline) | 30-120s |
| 8 | Generation WITH KV Cache | 10-30s |
| 9 | Load with FlashAttention-2 | 30-60s |
| 10 | Generate WITH Flash + Cache | 10-30s |
| 11 | Benchmarks & Plots | 5s |
| 12 | Technical Report | 1s |

**Total Esperado**: 2-5 minutos em GPU integrada

---

## 💡 Dicas de Otimização

1. **Usar Google Colab** (grátis com GPU):
   - Colab tem GPU dedicada (Tesla T4) → resultados muito melhores
   - Copie o notebook para Google Drive → abra em Colab

2. **Reduzir contexto** se houver OOM:
   ```python
   rag_context = rag_context[:5000]  # Apenas primeiros 5k caracteres
   ```

3. **Usar modelo ainda menor**:
   ```python
   model_name = "distilgpt2"  # Mais leve que TinyLlama
   ```

---

## Estrutura de Arquivos Esperada

```
Labo_P2_10/
├── Lab10_RAG_QLoRA_GPU_Optimization.ipynb  ✅ Gerado
├── README.md                                ✅ Gerado
├── SETUP.md                                 ✅ Este arquivo
├── requirements.txt                         ✅ Gerado
└── benchmark_comparison.png                  Gerado ao executar
```

---
