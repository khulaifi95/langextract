#!/usr/bin/env python3
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quick-start example for using Ollama with langextract."""

import argparse
import os
import shutil
import subprocess

from langextract import knowledge_graph
import langextract as lx


def run_extraction(model_id="gemma2:2b", temperature=0.3):
  """Run a simple extraction example using Ollama."""
  input_text = "Romeo loves Juliet, but Tybalt hates Romeo."

  prompt = (
      "Extract characters and their relationships from the text. "
      "Assign a unique ID to each character."
  )

  examples = [
      lx.data.ExampleData(
          text="Benvolio is a friend of Romeo.",
          extractions=[
              lx.data.Extraction(
                  uid="char1",
                  extraction_class="character",
                  extraction_text="Benvolio",
              ),
              lx.data.Extraction(
                  uid="char2",
                  extraction_class="character",
                  extraction_text="Romeo",
              ),
          ],
          relations=[
              lx.data.Relation(
                  relation_class="is_friend_of",
                  subject_uid="char1",
                  object_uid="char2",
              )
          ],
      )
  ]

  result = lx.extract(
      text_or_documents=input_text,
      prompt_description=prompt,
      examples=examples,
      language_model_type=lx.inference.OllamaLanguageModel,
      model_id=model_id,
      model_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
      temperature=temperature,
      fence_output=False,
      use_schema_constraints=False,
  )

  return result


def main():
  """Main function to run the quick-start example."""
  parser = argparse.ArgumentParser(description="Run Ollama extraction example")
  parser.add_argument(
      "--model-id",
      default=os.getenv("MODEL_ID", "gemma2:2b"),
      help="Ollama model ID (default: gemma2:2b or MODEL_ID env var)",
  )
  parser.add_argument(
      "--temperature",
      type=float,
      default=float(os.getenv("TEMPERATURE", "0.3")),
      help="Model temperature (default: 0.3 or TEMPERATURE env var)",
  )
  args = parser.parse_args()

  print(f"🚀 Running Ollama quick-start example with {args.model_id}...")
  print("-" * 50)

  try:
    result = run_extraction(
        model_id=args.model_id, temperature=args.temperature
    )

    print("Extractions:")
    for extraction in result.extractions:
      print(
          f"  - UID: {extraction.uid}, Class: {extraction.extraction_class}, "
          f"Text: '{extraction.extraction_text}'"
      )

    print("\nRelations:")
    for relation in result.relations:
      print(
          f"  - {relation.subject_uid} -> {relation.object_uid} "
          f"({relation.relation_class})"
      )

    # Generate and save the knowledge graph
    kg = knowledge_graph.to_knowledge_graph(result)
    output_filename = "knowledge_graph.gv"
    kg.render(output_filename, format="png", view=False)

    print(f"\n✅ SUCCESS! Ollama is working with langextract.")
    print(f"Knowledge graph saved to '{output_filename}.png'")

    # Check if graphviz is installed and provide instructions
    if not shutil.which("dot"):
      print("\nNOTE: To view the graph, you need to install Graphviz.")
      print("See: https://graphviz.org/download/")
    else:
      print(f"To view the graph, run: open {output_filename}.png")

    return True

  except ConnectionError as e:
    print(f"\nConnectionError: {e}")
    print("Make sure Ollama is running: 'ollama serve'")
    return False
  except subprocess.CalledProcessError as e:
    print(f"\nGraphviz Error: {e}")
    print("Graphviz is required to render the knowledge graph.")
    print("Please install it from: https://graphviz.org/download/")
    return False
  except Exception as e:
    print(f"\nError: {type(e).__name__}: {e}")
    return False


if __name__ == "__main__":
  success = main()
  exit(0 if success else 1)
