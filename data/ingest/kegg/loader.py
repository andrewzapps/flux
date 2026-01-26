import sys
import json
from pathlib import Path
from typing import List, Dict
import logging
from dotenv import load_dotenv

base_dir = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "src"))
from core.providers import get_neo4j_provider, get_embedding_provider

load_dotenv()

logger = logging.getLogger(__name__)


def load_kegg_pathways_to_neo4j(documents: List[Dict], neo4j_provider=None, embedding_provider=None) -> tuple[int, int]:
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
        
        if doc.get("source") != "kegg":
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
            "source": "kegg"
        })
        
        genes = metadata.get("genes", [])
        if isinstance(genes, list) and len(genes) > 0:
            for gene in genes[:100]:
                if isinstance(gene, dict):
                    gene_id = gene.get("id", "")
                    gene_name = gene.get("name", "")
                elif isinstance(gene, str):
                    parts = gene.split()
                    gene_id = parts[0] if parts else ""
                    gene_name = " ".join(parts[1:]) if len(parts) > 1 else ""
                else:
                    continue
                
                if gene_id:
                    gene_cypher = """
                    MERGE (g:Gene {id: $gene_id})
                    SET g.name = $name,
                        g.external_id = $external_id,
                        g.metadata = $metadata
                    WITH g
                    MATCH (p:Pathway {id: $pathway_id})
                    MERGE (p)-[:CONTAINS_GENE]->(g)
                    RETURN g.id AS gene_id
                    """
                    
                    neo4j_provider.execute_write(gene_cypher, {
                        "gene_id": gene_id,
                        "name": gene_name,
                        "external_id": gene_id,
                        "metadata": json.dumps({"source": "kegg"}),
                        "pathway_id": pathway_id
                    })
        
        compounds = metadata.get("compounds", [])
        if isinstance(compounds, list) and len(compounds) > 0:
            for compound in compounds[:100]:
                if isinstance(compound, dict):
                    compound_id = compound.get("id", "")
                    compound_name = compound.get("name", "")
                elif isinstance(compound, str):
                    compound_id = compound.strip()
                    compound_name = ""
                else:
                    continue
                
                if compound_id:
                    compound_cypher = """
                    MERGE (c:Compound {id: $compound_id})
                    SET c.name = $name,
                        c.external_id = $external_id,
                        c.metadata = $metadata
                    WITH c
                    MATCH (p:Pathway {id: $pathway_id})
                    MERGE (p)-[:CONTAINS_COMPOUND]->(c)
                    RETURN c.id AS compound_id
                    """
                    
                    neo4j_provider.execute_write(compound_cypher, {
                        "compound_id": compound_id,
                        "name": compound_name,
                        "external_id": compound_id,
                        "metadata": json.dumps({"source": "kegg"}),
                        "pathway_id": pathway_id
                    })
        
        reactions = metadata.get("reactions", [])
        if isinstance(reactions, list) and len(reactions) > 0:
            for reaction in reactions[:100]:
                if isinstance(reaction, dict):
                    reaction_id = reaction.get("id", "")
                    reaction_name = reaction.get("name", "")
                elif isinstance(reaction, str):
                    reaction_id = reaction.strip()
                    reaction_name = ""
                else:
                    continue
                
                if reaction_id:
                    reaction_cypher = """
                    MERGE (r:Reaction {id: $reaction_id})
                    SET r.name = $name,
                        r.external_id = $external_id,
                        r.metadata = $metadata
                    WITH r
                    MATCH (p:Pathway {id: $pathway_id})
                    MERGE (p)-[:CONTAINS_REACTION]->(r)
                    RETURN r.id AS reaction_id
                    """
                    
                    neo4j_provider.execute_write(reaction_cypher, {
                        "reaction_id": reaction_id,
                        "name": reaction_name,
                        "external_id": reaction_id,
                        "metadata": json.dumps({"source": "kegg"}),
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
        
        inserted += 1
        
        if inserted % 10 == 0:
            logger.info(f"Loaded {inserted} KEGG pathways into Neo4j...")
    
    logger.info(f"KEGG Neo4j loading complete: {inserted} inserted, {skipped} skipped")
    return inserted, skipped


def _create_indexes_and_constraints(neo4j_provider):
    constraints = [
        "CREATE CONSTRAINT gene_id IF NOT EXISTS FOR (g:Gene) REQUIRE g.id IS UNIQUE",
        "CREATE CONSTRAINT compound_id IF NOT EXISTS FOR (c:Compound) REQUIRE c.id IS UNIQUE"
    ]
    
    for constraint in constraints:
        neo4j_provider.execute_write(constraint)
    
    indexes = [
        "CREATE INDEX gene_external_id IF NOT EXISTS FOR (g:Gene) ON (g.external_id)",
        "CREATE INDEX gene_name IF NOT EXISTS FOR (g:Gene) ON (g.name)",
        "CREATE INDEX compound_external_id IF NOT EXISTS FOR (c:Compound) ON (c.external_id)",
        "CREATE INDEX compound_name IF NOT EXISTS FOR (c:Compound) ON (c.name)"
    ]
    
    for index in indexes:
        neo4j_provider.execute_write(index)


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent.parent
    documents_file = base_dir / "data/processed/kegg_documents.jsonl"
    
    if not documents_file.exists():
        print(f"Error: Documents file not found: {documents_file}")
        print("Please run the KEGG ingestion pipeline first to generate kegg_documents.jsonl")
        sys.exit(1)
    
    print("=" * 60)
    print("Loading KEGG Pathways into Neo4j Knowledge Graph")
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
    
    print("\nLoading KEGG pathways into Neo4j knowledge graph...")
    inserted, skipped = load_kegg_pathways_to_neo4j(documents)
    
    print(f"\n✓ Inserted {inserted} KEGG pathways into Neo4j")
    if skipped > 0:
        print(f"  (Skipped {skipped} pathways)")
    
    print("\n" + "=" * 60)
    print("KEGG Neo4j loading complete!")
    print("=" * 60)
