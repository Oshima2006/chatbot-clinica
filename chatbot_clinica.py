from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from groq import Groq
import chromadb
import uuid

base_de_conhecimento = [
    "A clínica funciona de segunda a sexta das 7h às 19h e aos sábados das 7h às 13h.",
    "A clínica aceita os convênios Unimed, Bradesco Saúde, SulAmérica, Amil e Hapvida.",
    "Pacientes particulares podem pagar com cartão de crédito, débito, Pix ou dinheiro.",
    "Realizamos os seguintes exames: hemograma completo, glicemia, colesterol, triglicerídeos, TSH, T4, urina e fezes.",
    "Os exames de sangue devem ser feitos em jejum de 8 horas.",
    "A clínica conta com as especialidades: clínica geral, cardiologia, ortopedia, dermatologia e ginecologia.",
    "Consultas podem ser agendadas pelo telefone (14) 3227-4891 ou pelo WhatsApp (14) 99823-4751.",
    "O cancelamento de consultas deve ser feito com no mínimo 24 horas de antecedência.",
    "A clínica fica na Rua Araújo Leite, 347, Jardim América, Bauru - SP.",
    "Em caso de emergência, o paciente deve ir diretamente ao pronto-socorro mais próximo."
]

modelo_embedding = SentenceTransformer("all-MiniLM-L6-v2")

cliente_chroma = chromadb.Client()
colecao = cliente_chroma.create_collection("clinica")

for i, texto in enumerate(base_de_conhecimento):
    vetor = modelo_embedding.encode(texto).tolist()
    colecao.add(documents=[texto], embeddings=[vetor], ids=[str(i)])

cliente_groq = Groq(api_key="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")

historico = {}

print("Bem-vindo ao chatbot da Clínica São Lucas!")
print()

user_id = input("Digite seu nome: ")
session_id = str(uuid.uuid4())

print()
print(f"Olá, {user_id}! Como posso te ajudar hoje?")
print("(Digite /new para iniciar uma nova sessão)")
print()

while True:
    pergunta = input("Você: ")

    if pergunta.strip() == "":
        continue

    if pergunta.strip() == "/new":
        session_id = str(uuid.uuid4())
        historico[session_id] = []
        print()
        print("Nova sessão iniciada. Como posso te ajudar?")
        print()
        continue

    if session_id not in historico:
        historico[session_id] = []

    vetor_pergunta = modelo_embedding.encode(pergunta).tolist()

    resultados = colecao.query(query_embeddings=[vetor_pergunta], n_results=2)
    contexto = "\n".join(resultados["documents"][0])

    historico[session_id].append({"role": "user", "content": pergunta})

    if len(historico[session_id]) > 20:
        historico[session_id] = historico[session_id][-20:]

    mensagens = [
        {
            "role": "system",
            "content": f"Você é um assistente virtual da Clínica São Lucas. Responda de forma educada e clara. Use APENAS as informações abaixo para responder. Se não souber a resposta, diga que não tem essa informação.\n\nINFORMAÇÕES DA CLÍNICA:\n{contexto}"
        }
    ] + historico[session_id]

    resposta = cliente_groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=mensagens
    )

    texto_resposta = resposta.choices[0].message.content

    historico[session_id].append({"role": "assistant", "content": texto_resposta})

    print()
    print(f"Bot: {texto_resposta}")
    print()
