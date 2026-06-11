#!/usr/bin/env python3
"""
Gerador de Dataset Sintético - Barbershop AI
Gera conversas de atendimento ao cliente com tool calling
em português brasileiro.
"""

import json
import random
from datetime import datetime, timedelta
from typing import List, Dict

# ============================================================
# DEFINIÇÃO DAS TOOLS (OpenAI-like schema)
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "agendar_horario",
            "description": "Agenda um horário na barbearia",
            "parameters": {
                "type": "object",
                "properties": {
                    "cliente_id": {"type": "string", "description": "ID do cliente"},
                    "servico": {"type": "string", "description": "Nome do serviço"},
                    "data_hora": {"type": "string", "description": "Data e hora no formato YYYY-MM-DD HH:MM"}
                },
                "required": ["cliente_id", "servico", "data_hora"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "listar_servicos",
            "description": "Lista todos os serviços disponíveis com preços",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "verificar_disponibilidade",
            "description": "Verifica horários disponíveis numa data",
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {"type": "string", "description": "Data no formato YYYY-MM-DD"}
                },
                "required": ["data"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cancelar_agendamento",
            "description": "Cancela um agendamento existente",
            "parameters": {
                "type": "object",
                "properties": {
                    "agendamento_id": {"type": "string", "description": "ID do agendamento"}
                },
                "required": ["agendamento_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "registrar_cliente",
            "description": "Registra um novo cliente no sistema",
            "parameters": {
                "type": "object",
                "properties": {
                    "nome": {"type": "string", "description": "Nome completo"},
                    "telefone": {"type": "string", "description": "Telefone com DDD"},
                    "email": {"type": "string", "description": "E-mail do cliente"}
                },
                "required": ["nome", "telefone"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "listar_produtos",
            "description": "Lista produtos disponíveis para venda",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "registrar_produto_vendido",
            "description": "Registra venda de produto",
            "parameters": {
                "type": "object",
                "properties": {
                    "produto_id": {"type": "string", "description": "ID do produto"},
                    "quantidade": {"type": "integer", "description": "Quantidade vendida"}
                },
                "required": ["produto_id", "quantidade"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "registrar_pagamento",
            "description": "Registra pagamento de um agendamento",
            "parameters": {
                "type": "object",
                "properties": {
                    "agendamento_id": {"type": "string", "description": "ID do agendamento"},
                    "valor": {"type": "number", "description": "Valor pago"},
                    "metodo": {"type": "string", "description": "Método: pix, dinheiro, cartao_credito, cartao_debito"}
                },
                "required": ["agendamento_id", "valor", "metodo"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "obter_informacoes_cliente",
            "description": "Obtém informações de um cliente",
            "parameters": {
                "type": "object",
                "properties": {
                    "cliente_id": {"type": "string", "description": "ID do cliente"}
                },
                "required": ["cliente_id"]
            }
        }
    }
]

SERVICOS = [
    ("corte masculino", 35.00),
    ("barba", 25.00),
    ("corte + barba", 55.00),
    ("sobrancelha", 15.00),
    ("pigmentação", 80.00),
    ("hidratação", 40.00),
    ("pezinho", 20.00),
]

PRODUTOS = [
    ("shampoo postiço", 25.00),
    ("pomada modeladora", 35.00),
    ("gel fixador", 28.00),
    ("óleo para barba", 45.00),
    ("creme hidratante", 38.00),
]

NOMES = [
    "Lucas", "Gabriel", "Pedro", "Matheus", "Bruno", "Rafael", "Felipe",
    "Thiago", "André", "Gustavo", "Marcos", "Vinícius", "Carlos", "Diego"
]

TELEFONES = [
    f"119{random.randint(1000, 9999)}{random.randint(1000, 9999)}"
    for _ in range(50)
]

# ============================================================
# HELPERS
# ============================================================

def random_date():
    days_ahead = random.randint(1, 30)
    hour = random.choice([9, 10, 11, 14, 15, 16, 17, 18, 19])
    dt = datetime.now() + timedelta(days=days_ahead)
    return dt.replace(hour=hour, minute=0, second=0, microsecond=0)

def format_date(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")

def format_date_only(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")

# ============================================================
# TEMPLATES DE CONVERSA (com tool calls)
# ============================================================

def gen_agendar_com_novo_cliente():
    """Cliente novo quer agendar"""
    nome = random.choice(NOMES)
    telefone = random.choice(TELEFONES)
    servico, preco = random.choice(SERVICOS)
    data = random_date()
    data_str = format_date(data)

    return [
        {"role": "user", "content": f"Olá, gostaria de agendar um {servico}"},
        {"role": "assistant", "content": "Claro! Para agendar, preciso dos seus dados. Qual seu nome completo?"},
        {"role": "user", "content": f"Meu nome é {nome}"},
        {"role": "assistant", "content": "Perfeito, {nome}. E seu telefone?"},
        {"role": "user", "content": telefone},
        {"role": "assistant", "content": "Certo! Agora vou cadastrar você e já agendar o horário."},
        {"role": "tool", "content": json.dumps({
            "name": "registrar_cliente",
            "arguments": {"nome": nome, "telefone": telefone}
        })},
        {"role": "tool", "content": json.dumps({
            "name": "agendar_horario",
            "arguments": {"cliente_id": "novo_cliente", "servico": servico, "data_hora": data_str}
        })},
        {"role": "assistant", "content": f"Pronto, {nome}! Seu horário está agendado para {data.strftime('%d/%m/%Y às %Hh').replace('0', ' ')}. O serviço é {servico} por R$ {preco:.2f}. Qualquer coisa é só falar!"}
    ]

def gen_agendar_com_cliente_existente():
    """Cliente existente quer agendar"""
    cliente_id = f"cli_{random.randint(100, 999)}"
    servico, preco = random.choice(SERVICOS)
    data = random_date()
    data_str = format_date(data)

    return [
        {"role": "user", "content": f"Boa tarde! Quero agendar um {servico}"},
        {"role": "assistant", "content": "Claro! Qual seu nome para eu encontrar seu cadastro?"},
        {"role": "user", "content": f"Sou o cliente {cliente_id}"},
        {"role": "tool", "content": json.dumps({
            "name": "obter_informacoes_cliente",
            "arguments": {"cliente_id": cliente_id}
        })},
        {"role": "assistant", "content": "Encontrei! Vamos agendar. Qual data e horário prefere?"},
        {"role": "user", "content": f"Quero no dia {format_date_only(data),} às {data.hour}h"},
        {"role": "tool", "content": json.dumps({
            "name": "verificar_disponibilidade",
            "arguments": {"data": format_date_only(data)}
        })},
        {"role": "assistant", "content": f"Temos disponibilidade às {data.hour}h. Confirmo o agendamento?"},
        {"role": "user", "content": "Sim, confirma por favor"},
        {"role": "tool", "content": json.dumps({
            "name": "agendar_horario",
            "arguments": {"cliente_id": cliente_id, "servico": servico, "data_hora": data_str}
        })},
        {"role": "assistant", "content": f"Muito bem! Agendado para {data.strftime('%d/%m/%Y às %Hh')}. {servico} no valor de R$ {preco:.2f}. Até lá!"}
    ]

def gen_listar_servicos():
    """Cliente quer ver lista de serviços"""
    servicos_text = "\n".join([f"- {s} (R$ {p:.2f})" for s, p in SERVICOS])

    return [
        {"role": "user", "content": "Quais serviços vocês oferecem?"},
        {"role": "tool", "content": json.dumps({
            "name": "listar_servicos",
            "arguments": {}
        })},
        {"role": "assistant", "content": f" Temos os seguintes serviços:\n{servicos_text}\n\nQual deles você gostaria de agendar?"}
    ]

def gen_verificar_disponibilidade():
    """Cliente quer ver disponibilidade"""
    data = random_date()
    data_str = format_date_only(data)
    horarios = [f"{h}h" for h in [9, 10, 11, 14, 15, 16, 17, 18, 19] if random.random() > 0.3]

    return [
        {"role": "user", "content": f"Tem horário disponível no dia {data.strftime('%d/%m')}"},
        {"role": "tool", "content": json.dumps({
            "name": "verificar_disponibilidade",
            "arguments": {"data": data_str}
        })},
        {"role": "assistant", "content": f"No dia {data.strftime('%d/%m')} temos disponíveis: {', '.join(horarios)}. Qual prefere?"}
    ]

def gen_cancelar_agendamento():
    """Cliente quer cancelar"""
    agendamento_id = f"age_{random.randint(1000, 9999)}"

    return [
        {"role": "user", "content": "Preciso cancelar meu agendamento"},
        {"role": "assistant", "content": "Sem problema. Qual o ID do agendamento?"},
        {"role": "user", "content": f"É o {agendamento_id}"},
        {"role": "tool", "content": json.dumps({
            "name": "cancelar_agendamento",
            "arguments": {"agendamento_id": agendamento_id}
        })},
        {"role": "assistant", "content": "Agendamento cancelado com sucesso! Se precisar remarcar, é só chamar."}
    ]

def gen_listar_produtos():
    """Cliente quer ver produtos"""
    produtos_text = "\n".join([f"- {p} (R$ {v:.2f})" for p, v in PRODUTOS])

    return [
        {"role": "user", "content": "Vocês vendem produtos para cabelo?"},
        {"role": "tool", "content": json.dumps({
            "name": "listar_produtos",
            "arguments": {}
        })},
        {"role": "assistant", "content": f" Sim! Temos:\n{produtos_text}\n\nAlgo que te interessa?"}
    ]

def gen_comprar_produto():
    """Cliente compra produto"""
    produto, valor = random.choice(PRODUTOS)
    produto_id = f"prod_{random.randint(1, 5)}"
    quantidade = random.randint(1, 3)

    return [
        {"role": "user", "content": f"Quero comprar {quantidade} {produto}"},
        {"role": "tool", "content": json.dumps({
            "name": "registrar_produto_vendido",
            "arguments": {"produto_id": produto_id, "quantidade": quantidade}
        })},
        {"role": "assistant", "content": f"Perfeito! Registrado: {quantidade}x {produto} = R$ {valor * quantidade:.2f}. Como prefere pagar?"}
    ]

def gen_registrar_pagamento():
    """Registrar pagamento"""
    agendamento_id = f"age_{random.randint(1000, 9999)}"
    valor = random.choice([35, 55, 80])
    metodo = random.choice(["pix", "dinheiro", "cartao_credito"])

    return [
        {"role": "user", "content": f"Pronto, quero pagar o agendamento {agendamento_id}"},
        {"role": "tool", "content": json.dumps({
            "name": "registrar_pagamento",
            "arguments": {"agendamento_id": agendamento_id, "valor": valor, "metodo": metodo}
        })},
        {"role": "assistant", "content": f"Pagamento registrado! R$ {valor:.2f} via {metodo}. Recebi, obrigado!"}
    ]

def gen_reagendar():
    """Cliente quer reagendar"""
    agendamento_id = f"age_{random.randint(1000, 9999)}"
    nova_data = random_date()
    nova_data_str = format_date(nova_data)

    return [
        {"role": "user", "content": "Olá, preciso remarcar meu horário"},
        {"role": "assistant", "content": "Claro! Qual o ID do agendamento?"},
        {"role": "user", "content": agendamento_id},
        {"role": "assistant", "content": "Entendi. Qual nova data e horário prefere?"},
        {"role": "user", "content": f"Novo horário: {format_date_only(nova_data)} às {nova_data.hour}h"},
        {"role": "tool", "content": json.dumps({
            "name": "cancelar_agendamento",
            "arguments": {"agendamento_id": agendamento_id}
        })},
        {"role": "tool", "content": json.dumps({
            "name": "agendar_horario",
            "arguments": {"cliente_id": "cliente_existente", "servico": "corte masculino", "data_hora": nova_data_str}
        })},
        {"role": "assistant", "content": f"Feito! Seu novo horário é {nova_data.strftime('%d/%m/%Y às %Hh')}. Qualquer coisa é só falar!"}
    ]

# ============================================================
# GERADOR PRINCIPAL
# ============================================================

GENERATORS = [
    gen_agendar_com_novo_cliente,
    gen_agendar_com_cliente_existente,
    gen_listar_servicos,
    gen_verificar_disponibilidade,
    gen_cancelar_agendamento,
    gen_listar_produtos,
    gen_comprar_produto,
    gen_registrar_pagamento,
    gen_reagendar,
]

def generate_conversation() -> Dict:
    """Gera uma conversa aleatória"""
    gen = random.choice(GENERATORS)
    messages = gen()

    return {
        "messages": messages,
        "tools": TOOLS
    }

def generate_dataset(n: int, output_file: str):
    """Gera n conversas e salva em JSONL"""
    with open(output_file, "w", encoding="utf-8") as f:
        for i in range(n):
            conv = generate_conversation()
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")
            if (i + 1) % 500 == 0:
                print(f"  [{i+1}/{n}] gerado...")

    print(f"\nDataset salvo em: {output_file}")
    print(f"Total: {n} conversas")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Gerador de dataset sintético - Barbershop AI")
    parser.add_argument("-n", "--num", type=int, default=3000, help="Número de conversas (default: 3000)")
    parser.add_argument("-o", "--output", type=str, default="dataset/synthetic_conversations.jsonl", help="Arquivo de saída")
    args = parser.parse_args()

    print(f"Gerando {args.num} conversas sintéticas...")
    generate_dataset(args.num, args.output)
