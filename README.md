# Barbershop AI 🤖💈

Fine-tuning QLoRA do **Qwen2.5-4B-Instruct** para atendimento ao cliente de barbearia com tool calling.

- **Modelo base:** Qwen/Qwen2.5-4B-Instruct
- **Hardware:** 2x RTX 3060 12GB (24GB VRAM total)
- **Método:** QLoRA 4-bit + DeepSpeed ZeRO-2
- **Objetivo:** Chat de atendimento com ferramentas (agendar, produtos, etc.)

---

## 📁 Estrutura do Projeto

```
barbershop-ai/
├── config/
│   └── qlora_config.yaml       # Configurações de treino
├── scripts/
│   ├── generate_synthetic_data.py  # Gerador de dataset sintético
│   └── train.py                # Script de treino
├── dataset/
│   └── synthetic_conversations.jsonl  # Dataset (gerado)
├── outputs/                    # Modelo treinado (output)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (Windows)

###1. Pré-requisitos

```powershell
# Instalar Python3.10+ (se não tiver)
# Baixar de: https://www.python.org/downloads/

# Verificar versão
python --version
```

### 2. Clonar o repositório

```powershell
git clone https://github.com/SEU_USUARIO/barbershop-ai.git
cd barbershop-ai
```

### 3. Criar ambiente virtual

```powershell
# Criar venv
python -m venv venv

# Ativar
.\venv\Scripts\activate

# Atualizar pip
python -m pip install --upgrade pip
```

### 4. Instalar dependências

```powershell
# Instalar requisitos
pip install -r requirements.txt

# Se tiver NVIDIA GPU (importante!)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 5. Gerar dataset sintético

```powershell
# Gerar 3000 conversas (ajuste conforme necessário)
python scripts/generate_synthetic_data.py -n 3000 -o dataset/synthetic_conversations.jsonl
```

### 6. Treinar o modelo

```powershell
# Treino com config padrão
python scripts/train.py

# Ou especificar config
python scripts/train.py config/qlora_config.yaml
```

---

## ⚙️ Configurações (config/qlora_config.yaml)

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `model_name` | Qwen/Qwen2.5-4B-Instruct | Modelo base |
| `num_train_epochs` | 2 | Épocas de treino |
| `per_device_train_batch_size` | 2 | Batch por GPU |
| `gradient_accumulation_steps` | 4 | Acumulação de gradiente |
| `learning_rate` | 2e-4 | Learning rate |
| `lora.r` | 64 | Rank LoRA |
| `lora.lora_alpha` | 16 | Alpha LoRA |

### Ajustando para seu hardware

**2x RTX 3060 12GB (padrão):** Já otimizado.

**1x RTX 3060 12GB:** Reduza batch para 1 e gradient_accumulation para 8.

**GPU maior (24GB+):** Aumente `per_device_train_batch_size` para 4.

---

## 🛠️ Tools Disponíveis (atendimento barbearia)

O modelo aprende a chamar estas ferramentas:

| Tool | Descrição |
|------|-----------|
| `agendar_horario` | Agenda serviço na barbearia |
| `listar_servicos` | Lista serviços + preços |
| `verificar_disponibilidade` | Verifica horários livres |
| `cancelar_agendamento` | Cancela agendamento |
| `registrar_cliente` | Cadastra novo cliente |
| `listar_produtos` | Lista produtos para venda |
| `registrar_produto_vendido` | Registra venda de produto |
| `registrar_pagamento` | Registra pagamento |
| `obter_informacoes_cliente` | Busca dados do cliente |

---

## 📊 Estimativas de Treino

| Config | GPUs | VRAM | Tempo |
|--------|------|------|-------|
| Padrão | 2x RTX 3060 12GB | 24GB | ~3-4h |
| Mínimo | 1x RTX 3060 12GB | 12GB | ~6-8h |
| Recomendado | 2x RTX 3060 12GB | 24GB | ~3-4h |

**Passos totais:** ~600
**Dataset:** 3000 conversas sintéticas

---

## 🖥️ Requisitos de Sistema (Windows)

### Mínimo
- **OS:** Windows 10/11 64-bit
- **RAM:** 16GB
- **GPU:** NVIDIA com12GB VRAM (4-bit quantized)
- **Espaço em disco:** 20GB

### Recomendado
- **OS:** Windows 11 64-bit
- **RAM:** 32GB
- **GPU:** 2x RTX 3060 12GB ou superior
- **Espaço em disco:** 30GB (SSD)

---

## 🐛 Troubleshooting (Windows)

### CUDA Out of Memory
Reduza `per_device_train_batch_size` para 1 no config.

### "No module named 'transformers'"
```powershell
.\venv\Scripts\activate
pip install transformers
```

### GPU não detectada
```powershell
# Verificar NVIDIA driver
nvidia-smi

# Verificar PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Erro ao instalar bitsandbytes
```powershell
# Instalar manualmente
pip install bitsandbytes-windows
```

### Erro DeepSpeed no Windows
Se DeepSpeed der problemas, remova do `requirements.txt` e desative no config:
```yaml
deepspeed:
  stage: 0 # desativa
```

---

## 📝 Personalizar Dataset

Edite `scripts/generate_synthetic_data.py` para adicionar:
- Novos templates de conversa
- Serviços específicos da barbearia
- Produtos do seu negócio
- Fluxos de atendimento personalizados

Depois regenere:
```powershell
python scripts/generate_synthetic_data.py -n 5000 -o dataset/synthetic_conversations.jsonl
```

---

## 🔧 Métricas e Logs

Durante o treino você verá:
```
Step10/600 | Loss: 1.234 | LR: 2.00e-04 | GPU Mem: 10.5/12.0 GB
```

Logs salvos em: `outputs/barbershop-qlora/logs/`

---

## 🤝 Contribuir

1. Fork o repositório
2. Crie uma branch (`git checkout -b feature/nova-funcionalidade`)
3. Commit (`git commit -m 'Adiciona nova funcionalidade'`)
4. Push (`git push origin feature/nova-funcionalidade`)
5. Abra um Pull Request

---

## 📄 Licença

MIT License
