import json
import os
from typing import List, Dict
from pydantic import BaseModel, ConfigDict, Field
from dotenv import load_dotenv

# Cloud-ready imports
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables from .env file
load_dotenv()

# 1. Define the Structure
class Relationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(description="The subject entity (e.g., Graph Neural Networks)")
    relation: str = Field(description="The verb/relationship (e.g., EVALUATED_ON)")
    target: str = Field(description="The object entity (e.g., Cora Dataset)")

class KnowledgeGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: List[str] = Field(description="List of unique entities extracted")
    relationships: List[Relationship] = Field(description="List of directed relationships")

class InformationExtractor:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

        self.llm = ChatGroq(
            temperature=0,
            model_name="openai/gpt-oss-20b",
            reasoning_effort="low",
            groq_api_key=api_key
        )

        # Groq holds the reply to the KnowledgeGraph schema
        self.structured_llm = self.llm.with_structured_output(
            KnowledgeGraph, method="json_schema", strict=True
        )

        self.prompt = PromptTemplate(
            template="""You are a world-class research assistant. Extract a Knowledge Graph from the following text.
            Focus on Research Methods, Datasets, Tasks, and Metrics.

            Text to analyze:
            {text}
            """,
            input_variables=["text"],
        )

    def chunk_text(self, text: str, chunk_size=4000):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=200)
        return splitter.split_text(text)

    def extract(self, text: str, max_chunks: int = 10) -> Dict:
        chunks = self.chunk_text(text)
        full_graph = {"entities": [], "relationships": []}

        num_to_process = min(len(chunks), max_chunks)
        print(f"  - Total chunks: {len(chunks)}. Processing {num_to_process}...")

        for i in range(num_to_process):
            try:
                print(f"    - Processing Chunk {i+1}/{num_to_process}...")
                _input = self.prompt.format_prompt(text=chunks[i])
                structured_data = self.structured_llm.invoke(_input.to_string())

                full_graph["entities"].extend(structured_data.entities)
                for rel in structured_data.relationships:
                    full_graph["relationships"].append({
                        "source": rel.source,
                        "relation": rel.relation,
                        "target": rel.target
                    })
            except Exception as e:
                print(f"    - Error on chunk {i+1}: {e}")

        # Clean up duplicates
        full_graph["entities"] = list(set(full_graph["entities"]))
        return full_graph

# --- TEST SCRIPT ---
if __name__ == "__main__":
    from ingestion import DocumentIngestion

    ingestor = DocumentIngestion()
    docs = ingestor.process_folder("./data")

    if docs:
        extractor = InformationExtractor()
        graph_data = extractor.extract(docs[0]['content'], max_chunks=5)

        with open("graph_data.json", "w") as f:
            json.dump(graph_data, f, indent=4)

        print("\nExtraction Complete! Data saved to graph_data.json")
        print(f"Extracted {len(graph_data['entities'])} unique entities.")