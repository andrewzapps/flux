#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from core.orchestration.graph import create_rag_graph
from core.orchestration.visualize import visualize_graph

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize the RAG graph")
    parser.add_argument("--png", type=str, default="graph.png", help="Output file (default: graph.png)")
    args = parser.parse_args()
    
    graph = create_rag_graph()
    visualize_graph(graph, output_path=args.png)
