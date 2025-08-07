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

"""Functions for converting extractions to knowledge graphs."""
from typing import Mapping

import graphviz

from langextract import data


def to_knowledge_graph(
    annotated_document: data.AnnotatedDocument,
) -> graphviz.Digraph:
  """Converts an annotated document to a knowledge graph.

  Args:
      annotated_document: The annotated document to convert.

  Returns:
      A graphviz.Digraph object representing the knowledge graph.
  """
  dot = graphviz.Digraph(comment="Knowledge Graph")

  if not annotated_document.extractions:
    return dot

  # Create a mapping from UID to extraction
  extraction_map: Mapping[str, data.Extraction] = {
      e.uid: e for e in annotated_document.extractions if e.uid
  }

  # Add nodes for each extraction
  for extraction in annotated_document.extractions:
    if extraction.uid:
      label = f"{extraction.extraction_class}\\n'{extraction.extraction_text}'"
      dot.node(extraction.uid, label)

  if not annotated_document.relations:
    return dot

  # Add edges for each relation
  for relation in annotated_document.relations:
    subject = extraction_map.get(relation.subject_uid)
    obj = extraction_map.get(relation.object_uid)

    if subject and obj:
      dot.edge(
          subject.uid,
          obj.uid,
          label=relation.relation_class,
      )

  return dot
