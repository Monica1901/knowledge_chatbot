from vector_store import initialize_vector_store
from rag_chat import answer_question
import time


def main():

    # Initialize DB and embedding model
    collection, embedding_model = initialize_vector_store()

    while True:
        question = input("Ask a question: ")

        if question.lower() in ["exit", "quit", "no"]:
            print("Bye bye 👋")
            break
        start_time = time.time()
        answer = answer_question(question, collection, embedding_model)
        end_time = time.time()
        total_time = end_time - start_time
        print("\nAnswer:\n")
        print(answer)
        print("\n---------------------------\n")
        print(f"\n⏱ Total processing time: {total_time:.2f} seconds")

        follow_up = input("Do you have another question? (yes/no): ")

        if follow_up.lower() == "no":
            print("Bye bye 👋")
            break


if __name__ == "__main__":
    main()
