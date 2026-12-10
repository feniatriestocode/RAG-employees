# Architecture diagrams

| File | What it shows |
|---|---|
| [01-production-architecture.md](01-production-architecture.md) | Task 1.1: production / deployment architecture (components, environments, scaling) |
| [production-architecture.drawio](production-architecture.drawio) | Same diagram as an editable draw.io file |
| [02-high-level-flow.md](02-high-level-flow.md) | Task 1.2: data, process and component flow (system overview, LangGraph agent graph, example sequence) |
| [rendered/](rendered/) | PNG/SVG exports of every diagram |
| [../architecture.md](../architecture.md) | Design choices, assumptions and open questions behind the diagrams |

## Re-rendering

Diagrams are code. Mermaid blocks render natively on GitHub/GitLab and in VS Code's Markdown preview. To regenerate the exports:

```bash
# Mermaid → SVG/PNG (one block per .mmd file)
npx -y @mermaid-js/mermaid-cli -i diagram.mmd -o rendered/diagram.svg -b white
```

The draw.io file is generated from [`tools/make_production_drawio.py`](tools/make_production_drawio.py) (layout as data), and can then be edited by hand in draw.io:

```bash
python tools/make_production_drawio.py production-architecture.drawio
```
