import importlib

packages = [
    "langgraph",
    "langchain",
    "langchain_community",
    "langchain_google_genai",
    "langchain_chroma",
    "langchain_huggingface",
    "sentence_transformers",
    "chromadb",
    "pypdf",
    "docx2txt",
    "streamlit",
    "dotenv"
]

print("\nChecking project dependencies...\n")

for package in packages:
    try:
        importlib.import_module(package)
        print(f"SUCCESS: {package}")
    except Exception as e:
        print(f"FAILED: {package} - {e}")

print("\nDependency verification completed!")