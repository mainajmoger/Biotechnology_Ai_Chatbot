from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------
# BIOTECHNOLOGY AI CHATBOT
# ----------------------------------

print("=" * 45)
print("       BIOTECHNOLOGY AI CHATBOT")
print("=" * 45)

print("Welcome! Ask me anything about Biotechnology.")
print("Type 'exit' to stop the chatbot.")

# ----------------------------------
# KNOWLEDGE DATABASE
# ----------------------------------

knowledge = {

    "dna": {
        "questions": [
            "what is dna",
            "explain dna",
            "tell me about dna",
            "what does dna do"
        ],
        "answer": "DNA (Deoxyribonucleic Acid) stores genetic information in living organisms. It contains instructions for growth, development and reproduction."
    },

    "rna": {
        "questions": [
            "what is rna",
            "explain rna",
            "what does rna do"
        ],
        "answer": "RNA (Ribonucleic Acid) plays an important role in protein synthesis and gene expression."
    },

    "protein": {
        "questions": [
            "what are proteins",
            "explain protein",
            "what is protein"
        ],
        "answer": "Proteins are biological molecules made up of amino acids. They perform important functions such as growth, repair and enzyme activity."
    },

    "biotechnology": {
        "questions": [
            "what is biotechnology",
            "explain biotechnology",
            "tell me about biotechnology",
            "applications of biotechnology"
        ],
        "answer": "Biotechnology uses living organisms, cells and biological systems to develop useful products and technologies in medicine, agriculture and industry."
    },

    "cell": {
        "questions": [
            "what is a cell",
            "explain cell",
            "what are cells"
        ],
        "answer": "A cell is the basic structural and functional unit of life. All living organisms are made up of one or more cells."
    },

    "enzyme": {
        "questions": [
            "what are enzymes",
            "what is an enzyme",
            "explain enzymes"
        ],
        "answer": "Enzymes are biological catalysts that speed up chemical reactions without being consumed in the reaction."
    },

    "gene": {
        "questions": [
            "what is a gene",
            "explain genes",
            "what are genes"
        ],
        "answer": "A gene is a segment of DNA that contains information to produce a functional product, such as a protein or RNA."
    },

    "genetics": {
        "questions": [
            "what is genetics",
            "explain genetics",
            "what is heredity"
        ],
        "answer": "Genetics is the branch of biology that studies genes, heredity and variation in living organisms."
    },

    "bioinformatics": {
        "questions": [
            "what is bioinformatics",
            "explain bioinformatics",
            "tell me about bioinformatics",
            "applications of bioinformatics"
        ],
        "answer": "Bioinformatics combines biology, computer science and statistics to store, analyze and interpret biological data such as DNA and protein sequences."
    },

    "computational biology": {
        "questions": [
            "what is computational biology",
            "explain computational biology",
            "tell me about computational biology",
            "what is the use of computational biology"
        ],
        "answer": "Computational biology uses mathematical models, computer algorithms and computational tools to understand biological systems and solve biological problems."
    },

    "glutaminase": {
        "questions": [
            "what is glutaminase",
            "explain glutaminase",
            "function of glutaminase"
        ],
        "answer": "Glutaminase is an enzyme that converts glutamine into glutamate and ammonia. It has applications in biotechnology, food processing and biomedical research."
    },

    "cancer": {
        "questions": [
            "what is cancer",
            "explain cancer",
            "how does cancer develop"
        ],
        "answer": "Cancer is a group of diseases involving uncontrolled growth and division of abnormal cells. Research in biotechnology helps scientists study cancer and develop diagnostic and treatment approaches."
    },

    "microorganism": {
        "questions": [
            "what are microorganisms",
            "what is a microorganism",
            "explain microorganisms"
        ],
        "answer": "Microorganisms are tiny living organisms such as bacteria, fungi and some algae. They are widely used in biotechnology and industrial processes."
    },

    "pcr": {
        "questions": [
            "what is pcr",
            "explain pcr",
            "what is polymerase chain reaction"
        ],
        "answer": "PCR (Polymerase Chain Reaction) is a laboratory technique used to amplify a specific DNA sequence and produce millions of copies."
    },

    "fermentation": {
        "questions": [
            "what is fermentation",
            "explain fermentation",
            "applications of fermentation"
        ],
        "answer": "Fermentation is a biological process in which microorganisms convert substances into useful products such as alcohol, organic acids and fermented foods."
    },

    "stem cell": {
        "questions": [
            "what are stem cells",
            "what is a stem cell",
            "explain stem cells"
        ],
        "answer": "Stem cells are special cells that can self-renew and differentiate into different cell types. They are important in research and regenerative medicine."
    }
}

# ----------------------------------
# PREPARE TRAINING QUESTIONS
# ----------------------------------

training_questions = []
training_answers = []

for topic, details in knowledge.items():

    for question in details["questions"]:

        training_questions.append(question)
        training_answers.append(topic)

# ----------------------------------
# NLP MODEL
# ----------------------------------

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

question_vectors = vectorizer.fit_transform(
    training_questions
)

print("\nChatbot is ready!")
print("Knowledge database loaded successfully!")

# ----------------------------------
# CHATBOT INTERACTION
# ----------------------------------

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("\nBot: Thank you for using Biotechnology AI Chatbot!")
        break

    if not question:
        print("Bot: Please enter a question.")
        continue

    # Convert question into numerical features
    question_vector = vectorizer.transform([question])

    # Calculate similarity with training questions
    similarities = cosine_similarity(
        question_vector,
        question_vectors
    )[0]

    # Find the most similar question
    best_index = similarities.argmax()

    best_score = similarities[best_index]

    predicted_topic = training_answers[best_index]

    # Generate response
    if best_score >= 0.20:

        answer = knowledge[predicted_topic]["answer"]

        print("\nBot:", answer)

        print("Topic:", predicted_topic.title())

    else:

        print("\nBot: Sorry, I don't know that answer yet.")
        print("Try asking another biotechnology question.")