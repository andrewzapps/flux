import sys
import json
from pathlib import Path
from typing import List, Dict, Optional
import logging
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from core.providers import get_neo4j_provider, get_embedding_provider

load_dotenv()

logger = logging.getLogger(__name__)


def load_pathways_to_neo4j(documents: List[Dict], neo4j_provider=None, embedding_provider=None) -> tuple[int, int]:
    if neo4j_provider is None:
        neo4j_provider = get_neo4j_provider()
    
    if embedding_provider is None:
        embedding_provider = get_embedding_provider()
    
    inserted = 0
    skipped = 0
    
    _create_indexes_and_constraints(neo4j_provider)
    
    for doc in documents:
        if doc.get("document_type") != "pathway":
            continue
        
        pathway_id = doc.get("external_id")
        if not pathway_id:
            skipped += 1
            continue
        
        content = doc.get("content", "")
        if not content:
            skipped += 1
            continue
        
        max_chars = 30000
        if len(content) > max_chars:
            content = content[:max_chars]
        
        embedding = embedding_provider.embed_query(content)
        embedding_list = embedding.tolist()
        
        pathway_cypher = """
        MERGE (p:Pathway {id: $pathway_id})
        SET p.name = $name,
            p.description = $description,
            p.external_id = $external_id,
            p.embedding = $embedding,
            p.metadata = $metadata,
            p.source = $source
        RETURN p.id AS pathway_id
        """
        
        metadata = doc.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        
        neo4j_provider.execute_write(pathway_cypher, {
            "pathway_id": pathway_id,
            "name": doc.get("title", ""),
            "description": content,
            "external_id": pathway_id,
            "embedding": embedding_list,
            "metadata": json.dumps(metadata),
            "source": doc.get("source", "reactome")
        })
        
        contained_events = metadata.get("contained_events", [])
        if not contained_events:
            contained_events = doc.get("contained_events", [])
        
        if isinstance(contained_events, list) and len(contained_events) > 0:
            for event in contained_events[:50]:
                if isinstance(event, dict):
                    event_id = event.get("stId") or event.get("id")
                    event_name = event.get("displayName") or event.get("name", "")
                    
                    if event_id:
                        reaction_cypher = """
                        MERGE (r:Reaction {id: $reaction_id})
                        SET r.name = $name,
                            r.metadata = $metadata
                        WITH r
                        MATCH (p:Pathway {id: $pathway_id})
                        MERGE (p)-[:PATHWAY_CONTAINS_REACTION]->(r)
                        RETURN r.id AS reaction_id
                        """
                        
                        neo4j_provider.execute_write(reaction_cypher, {
                            "reaction_id": event_id,
                            "name": event_name,
                            "metadata": json.dumps(event),
                            "pathway_id": pathway_id
                        })
        
        species = metadata.get("species")
        if species:
            species_cypher = """
            MERGE (s:Species {name: $species_name})
            WITH s
            MATCH (p:Pathway {id: $pathway_id})
            MERGE (p)-[:IN_SPECIES]->(s)
            """
            
            neo4j_provider.execute_write(species_cypher, {
                "species_name": species,
                "pathway_id": pathway_id
            })
        
        compartments = metadata.get("compartment", [])
        if isinstance(compartments, list):
            for comp in compartments:
                if isinstance(comp, dict):
                    comp_name = comp.get("displayName") or comp.get("name", "")
                    if comp_name:
                        comp_cypher = """
                        MERGE (c:Compartment {name: $comp_name})
                        WITH c
                        MATCH (p:Pathway {id: $pathway_id})
                        MERGE (p)-[:IN_COMPARTMENT]->(c)
                        """
                        
                        neo4j_provider.execute_write(comp_cypher, {
                            "comp_name": comp_name,
                            "pathway_id": pathway_id
                        })
            
        inserted += 1
        
        if inserted % 10 == 0:
            logger.info(f"Loaded {inserted} pathways into Neo4j...")
    
    logger.info(f"Neo4j loading complete: {inserted} inserted, {skipped} skipped")
    return inserted, skipped


def _create_indexes_and_constraints(neo4j_provider):
    constraints = [
        "CREATE CONSTRAINT pathway_id IF NOT EXISTS FOR (p:Pathway) REQUIRE p.id IS UNIQUE",
        "CREATE CONSTRAINT reaction_id IF NOT EXISTS FOR (r:Reaction) REQUIRE r.id IS UNIQUE",
        "CREATE CONSTRAINT species_name IF NOT EXISTS FOR (s:Species) REQUIRE s.name IS UNIQUE",
        "CREATE CONSTRAINT compartment_name IF NOT EXISTS FOR (c:Compartment) REQUIRE c.name IS UNIQUE"
    ]
    
    for constraint in constraints:
        neo4j_provider.execute_write(constraint)
    
    indexes = [
        "CREATE INDEX pathway_external_id IF NOT EXISTS FOR (p:Pathway) ON (p.external_id)",
        "CREATE INDEX reaction_name IF NOT EXISTS FOR (r:Reaction) ON (r.name)",
        "CREATE INDEX pathway_source IF NOT EXISTS FOR (p:Pathway) ON (p.source)"
    ]
    
    for index in indexes:
        neo4j_provider.execute_write(index)


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent.parent
    documents_file = base_dir / "data/processed/documents.jsonl"
    
    if not documents_file.exists():
        print(f"Error: Documents file not found: {documents_file}")
        print("Please run the ingestion pipeline first to generate documents.jsonl")
        sys.exit(1)
    
    print("=" * 60)
    print("Loading Pathways into Neo4j Knowledge Graph")
    print("=" * 60)
    print(f"\nReading documents from: {documents_file}")
    
    documents = []
    with open(documents_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    documents.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    
    print(f"Loaded {len(documents)} documents from file")
    
    if not documents:
        print("No documents to load. Exiting.")
        sys.exit(1)
    
    print("\n[Step 7] Loading pathways into Neo4j knowledge graph...")
    inserted, skipped = load_pathways_to_neo4j(documents)
    
    print(f"\n✓ Inserted {inserted} pathways into Neo4j")
    if skipped > 0:
        print(f"  (Skipped {skipped} pathways)")
    
    print("\n" + "=" * 60)
    print("Neo4j loading complete!")
    print("=" * 60)
