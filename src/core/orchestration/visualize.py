from typing import Optional


def visualize_graph(graph, output_path: Optional[str] = None, display_inline: bool = False):
    graph_data = graph.get_graph()
    image_data = graph_data.draw_mermaid_png()
    
    if display_inline:
        try:
            from IPython.display import Image, display  # type: ignore[import-untyped]
            display(Image(image_data))
            return
        except ImportError:
            pass
    
    path = output_path or "graph.png"
    with open(path, "wb") as f:
        f.write(image_data)
