from flask import Flask, request, jsonify, render_template
from index import indice
from embeddings import embeddings, modelo
import numpy as np
from embeddings import embeddings, modelo, CORPUSS
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/buscar", methods=["POST"])
def buscar():
    query = request.json.get("query", "")
    query_vector = modelo.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    distancias, indices = indice.search(query_vector, 3)

    resultados = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:  # FAISS devuelve -1 cuando no hay resultado
            continue
        resultados.append({
            "texto": CORPUSS[int(idx)]["texto"],
            "distancia": round(float(distancias[0][i]), 4)
        })

    return jsonify(resultados)

if __name__ == "__main__":
    app.run(debug=True)