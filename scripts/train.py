#!/usr/bin/env python3
"""
Treino QLoRA - Barbershop AI
2x RTX 3060 12GB + DeepSpeed ZeRO-2
Modelo: Qwen2.5-4B-Instruct
"""

import os
import sys
import yaml
import torch
from dataclasses import dataclass
from typing import List, Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# ============================================================
# CHATML FORMATTER (Qwen compatible)
# ============================================================

CHAT_TEMPLATE = """{% for message in messages %}
{% if loop.first and messages[0]['role'] != 'system' %}<|im_start|>system
Você é um assistente de atendimento de barbearia. Use as ferramentas disponíveis para ajudar clientes.<|im_end|>
{% endif %}<|im_start|>{{ message['role'] }}
{{- ' ' + message['content'] if message['content'] else '' }}
{% if message['role'] == 'tool' %}<|im_end|>
{% endif %}<|im_end|>
{% endfor %}
{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

def format_chatml(example):
    """Converte dataset para formato ChatML"""
    messages = example["messages"]
    tools = example.get("tools", [])

    system_msg = ("Você é um assistente de atendimento de barbearia. "
 "Use as ferramentas disponíveis para ajudar clientes. "
                  "Quando precisar chamar uma ferramenta, use o formato:\n"
                  "<|im_start|>tool\n"
                  '{"name": "nome_da_funcao", "arguments": {...}}\n'
                  "<|im_end|>\n")

    formatted = [system_msg] + messages
    text = CHAT_TEMPLATE.format(
        messages=formatted,
        add_generation_prompt=True
    )
    return {"text": text}

# ============================================================
# DATA COLLATOR COM TOOL CALLING
# ============================================================

@dataclass
class DataCollatorForChatML(DataCollatorForLanguageModeling):
    """Data collator que formata corretamente tool calls"""

    def __call__(self, examples: List[dict]) -> dict:
        batch = super().__call__(examples)
        return batch

# ============================================================
# LOAD DATASET
# ============================================================

def load_and_prepare_dataset(dataset_path: str, tokenizer, max_length: int):
    """Carrega e formata o dataset"""
    print(f"Carregando dataset: {dataset_path}")

    def tokenize(example):
        text = format_chatml(example)
        result = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=False
        )
        return result

    dataset = load_dataset("json", data_files=dataset_path, split="train")
    print(f"  Dataset carregado: {len(dataset)} exemplos")

    tokenized = dataset.map(tokenize, remove_columns=["messages", "tools"], desc="Tokenizando")
    tokenized = tokenized.filter(lambda x: len(x["input_ids"]) > 100, desc="Filtrando curtos")
    print(f"  Após filtro: {len(tokenized)} exemplos")

    return tokenized

# ============================================================
# LOAD MODEL COM QLoRA
# ============================================================

def load_model_and_tokenizer(model_name: str, config: dict):
    """Carrega modelo com QLoRA"""
    print(f"\nCarregando modelo: {model_name}")
    print(f"  GPU count: {torch.cuda.device_count()}")
    print(f"  VRAM total: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        quantization_config=None
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        r=config["lora"]["r"],
        bias=config["lora"]["bias"],
        task_type=config["lora"]["task_type"],
        target_modules=config["lora"]["target_modules"]
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer

# ============================================================
# MAIN TRAIN
# ============================================================

def main():
    if len(sys.argv) < 2:
        config_path = "config/qlora_config.yaml"
    else:
        config_path = sys.argv[1]

    with open(config_path) as f:
        config = yaml.safe_load(f)

    set_seed(config["seed"])

    dataset_path = config.get("dataset_path", "dataset/synthetic_conversations.jsonl")
    model_name = config["model_name"]
    output_dir = config["output_dir"]
    max_seq_length = config["max_seq_length"]

    model, tokenizer = load_model_and_tokenizer(model_name, config)
    train_dataset = load_and_prepare_dataset(dataset_path, tokenizer, max_seq_length)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        num_train_epochs=config["training"]["num_train_epochs"],
        learning_rate=config["training"]["learning_rate"],
        warmup_ratio=config["training"]["warmup_ratio"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        weight_decay=config["training"]["weight_decay"],
        fp16=config["training"]["fp16"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"]["eval_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        gradient_checkpointing=config["training"]["gradient_checkpointing"],
        optim=config["training"]["optim"],
        deepspeed=config.get("deepspeed"),
        remove_unused_columns=config["remove_unused_columns"],
        report_to=None,
        dataloader_num_workers=0,
        prefetch_factor=None,
    )

    data_collator = DataCollatorForChatML(
        tokenizer=tokenizer,
        mlm=False,
        return_tensors="pt"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
 tokenizer=tokenizer,
    )

    print("\n" + "="*60)
    print("INICIANDO TREINO")
    print("="*60)
    print(f"  Passos totais: ~{len(train_dataset) // (config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps'])}")
    print(f"  GPUs: {torch.cuda.device_count()}")
    print(f"  Output: {output_dir}")
    print("="*60 + "\n")

    trainer.train()

    print("\nTreino finalizado. Salvando modelo...")
    trainer.save_model(f"{output_dir}/final")
    print(f"Modelo salvo em: {output_dir}/final")

if __name__ == "__main__":
    main()
