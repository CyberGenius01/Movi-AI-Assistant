from model.graph import movi
from IPython.display import display, Image

res = movi.get_graph().draw_mermaid_png()
with open("wrokflow.png", "wb") as f:
    f.write(res)
display(Image(filename="wrokflow.png"))