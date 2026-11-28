from rag_pipeline import RAGPipeline

rag = RAGPipeline()
rag.load_existing_documents()

questions = [
    "What is the minimum attendance percentage required for a student to be eligible to appear for end semester examinations?",
    "What is the maximum number of marks allotted for mid-semester examinations in a theory subject?",
    "What is the procedure for a student who fails a subject in the end-semester examination?"
]

for question in questions:
    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)

    try:
        result = rag.ask(question)

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")
        for source in result["sources"]:
            print(
                source["document"],
                "| Page:",
                source["page"]
            )

    except Exception as error:
        print("\nERROR:", error)