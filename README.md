<p align="center">
  <img src="docs/images/logo.png" alt="K3-Node Logo" width="180"/>
</p>

<h1 align="center">K3-Node</h1>

<p align="center">
  <b>Write your graph neural network once. Train it on PyTorch, TensorFlow or JAX, and ship it anywhere.</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/k3-node/"><img src="https://img.shields.io/pypi/v/k3-node.svg" alt="PyPI"></a>
  <a href="https://github.com/anas-rz/k3-node/stargazers"><img src="https://img.shields.io/github/stars/anas-rz/k3-node?style=social" alt="GitHub stars"></a>
  <a href="https://anas-rz.github.io/k3-node/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg" alt="Documentation"></a>
  <a href="https://github.com/anas-rz/k3-node/actions/workflows/test_torch.yml"><img src="https://github.com/anas-rz/k3-node/actions/workflows/test_torch.yml/badge.svg" alt="PyTorch tests"></a>
  <a href="https://github.com/anas-rz/k3-node/actions/workflows/test_tensorflow.yml"><img src="https://github.com/anas-rz/k3-node/actions/workflows/test_tensorflow.yml/badge.svg" alt="TensorFlow tests"></a>
  <a href="https://github.com/anas-rz/k3-node/actions/workflows/test_jax.yml"><img src="https://github.com/anas-rz/k3-node/actions/workflows/test_jax.yml/badge.svg" alt="JAX tests"></a>
  <a href="https://github.com/anas-rz/k3-node/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#-your-first-gnn-in-60-seconds">Quickstart</a> ·
  <a href="#-everything-you-get-free-and-mit-licensed">What you get</a> ·
  <a href="#-coming-from-pytorch-geometric">Coming from PyG</a> ·
  <a href="#-pre-trained-foundation-models">Pre-trained models</a> ·
  <a href="https://anas-rz.github.io/k3-node/">Docs</a>
</p>

---

## The problem

You found the right GNN paper. The reference code is in PyTorch Geometric, but your team trains on JAX or deploys with TensorFlow. Now you have three bad options:

1. **Rewrite** the layers yourself and hope the numbers still match.
2. **Move your stack** to the framework the paper happened to use.
3. **Maintain two codebases** and keep them in sync forever.

## The fix

**K3-Node** is a graph neural network library built natively on **[Keras 3](https://keras.io/keras_3/)**. It follows PyTorch Geometric's public API, so the code you write looks like PyG code, and it runs unchanged on all three backends:

```bash
KERAS_BACKEND=torch      python train.py
KERAS_BACKEND=jax        python train.py
KERAS_BACKEND=tensorflow python train.py
```

You keep your models when your infrastructure changes. Every model is a plain `keras.Model`, so `compile`, `fit`, callbacks, mixed precision and distribution work as they do for any other Keras model.

---

## ⚡ Your first GNN in 60 seconds

```bash
pip install k3-node torch          # or jax / tensorflow, whichever you already use
export KERAS_BACKEND=torch         # set before importing keras or k3_node
```

```python
from k3_node.datasets import Planetoid
from k3_node.tasks import NodeClassifier

cora = Planetoid("data/Planetoid", name="Cora")[0]

clf = NodeClassifier(backbone="gcn", hidden_channels=64, num_layers=2, dropout=0.5)
clf.fit(cora, epochs=100, lr=0.01)
print(clf.evaluate(cora, mask="test_mask"))
```

That's a trained graph neural network in five lines. The loss, readout and metrics are picked for you. `GraphClassifier`, `GraphRegressor`, `NodeRegressor` and `LinkPredictor` work the same way.

When you want full control, write the model yourself. If you know PyG or Keras, you already know how:

```python
import keras
from keras import ops
from k3_node.layers import GCNConv

class GCN(keras.Model):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def call(self, x, edge_index):
        x = ops.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

model = GCN(in_channels=16, hidden_channels=32, out_channels=7)
x = ops.ones((10, 16))
edge_index = ops.convert_to_tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype="int64")
print(model(x, edge_index).shape)  # (10, 7), on every backend
```

---

## 🎁 Everything you get, free and MIT-licensed

| You get | What it replaces |
|---|---|
| **65 convolution layers** at PyG parity: `GCNConv`, `GATv2Conv`, `TransformerConv`, `GPSConv`, `PNAConv`, `SchNet`, `DimeNetPlusPlus`, `ViSNet`, … | Porting and debugging each layer per framework |
| **31 pooling, 26 aggregation and 11 normalization operators**, from `global_mean_pool` to `SetTransformerAggregation`, `DMoNPooling` and `GraphNorm` | Hand-written scatter and segment code for every backend |
| **46 ready-made models**: `GAE`, `VGAE`, `DeepGraphInfomax`, `Node2Vec`, `LINKX`, `LightGCN`, `SGFormer`, `Polynormer`, `LPFormer`, … | Re-implementing papers from scratch |
| **Pre-trained foundation models** with one-call download and load: GraphMAE2, Graphormer (2D & 3D), GraphGPS, GROVER, Mole-BERT, Uni-Mol, and MatGL potentials (CHGNet, M3GNet, MEGNet, …) | Converting PyTorch checkpoints by hand |
| **A complete data stack**: `Data`, `HeteroData`, `Batch`, `TemporalData`, `NeighborLoader`, `ClusterLoader`, `GraphSAINTSampler`, 62 transforms and standard datasets | Writing your own samplers and data pipeline |
| **Scikit-learn-style task estimators** (`NodeClassifier`, `LinkPredictor`, …) | Boilerplate training loops |
| **Tabular-to-graph ETL**: CSV or DataFrame to graph with `TableToGraph` | Custom feature encoding and edge-building scripts |
| **Production export** to ONNX, TensorRT and TFLite, plus lightweight `ONNXModel` serving | A separate deployment rewrite |
| **Hugging Face Hub integration**: `push_to_hub` / `from_pretrained` with auto-generated model cards | Manual weight uploads and docs |
| **GraphRAG and KG-LLM connectors**: subgraph retrieval, verbalization and GNN soft prompts for LLMs | Glue code between your knowledge graph and your LLM |
| **93 example notebooks**, one-click in Colab, covering node, link and graph tasks, molecules, point clouds, knowledge graphs and large-graph training | Weeks of figuring out "how do I actually train this?" |

---

## ✅ Why you can trust the numbers

A GNN library is only useful if its layers compute the right thing. K3-Node checks that in four ways:

- **1,100+ unit tests** run on **every backend** in CI (PyTorch, TensorFlow and JAX each get their own workflow; see the badges above).
- **Reference parity tests** ([`tests_reference/`](tests_reference)) compare outputs against PyTorch Geometric, MatGL and Uni-Mol implementations, and against the original authors' checkpoints.
- **Training tests** ([`tests_training/`](tests_training)) confirm that every layer's weights actually learn, not just that they run.
- **Compiled-vs-eager and cross-backend consistency tests** catch the bugs that only show up under `jit` or on one framework.

> **Our commitment:** if a K3-Node layer gives a different result than its PyTorch Geometric counterpart on the same inputs and weights, we treat it as a bug. [Open an issue](https://github.com/anas-rz/k3-node/issues) with a minimal reproduction and it gets fixed.

You're never locked in: the code is MIT-licensed, models are standard Keras objects, and you can export any trained model to ONNX and serve it without K3-Node installed.

Full layer-by-layer parity status: [Checklist.md](Checklist.md).

---

## 🔁 Coming from PyTorch Geometric?

Most of your code carries over. Change the imports, then run on whichever backend you like:

| PyTorch Geometric | K3-Node |
|---|---|
| `from torch_geometric.nn import GCNConv, GATConv` | `from k3_node.layers import GCNConv, GATConv` |
| `from torch_geometric.nn import global_mean_pool` | `from k3_node.layers import global_mean_pool` |
| `from torch_geometric.data import Data, Batch` | `from k3_node.data import Data, Batch` |
| `from torch_geometric.loader import NeighborLoader` | `from k3_node.loader import NeighborLoader` |
| `from torch_geometric.datasets import Planetoid` | `from k3_node.datasets import Planetoid` |
| `class Net(torch.nn.Module)` + manual loop | `class Net(keras.Model)` + `model.fit(...)` |
| `torch.relu(x)` | `keras.ops.relu(x)` |

The [example notebooks](https://anas-rz.github.io/k3-node/examples/) follow the architectures of [PyG's own examples](https://github.com/pyg-team/pytorch_geometric/tree/master/examples), so you can put them side by side.

---

## 🧠 Pre-trained foundation models

Download the authors' official checkpoints and load them into Keras with one call each. They then run, and fine-tune, on any backend.

```python
from k3_node.models.mole_bert import MoleBERT, download_mole_bert_checkpoint, load_mole_bert_weights

model = MoleBERT(num_layer=5, emb_dim=300, num_tasks=1)
load_mole_bert_weights(model, download_mole_bert_checkpoint())
```

| Model | What it's for | Loader |
|---|---|---|
| **GraphMAE2** | Self-supervised masked graph autoencoder | `k3_node.models.graphmae2`: `download_graphmae2_checkpoint`, `load_graphmae2_weights` |
| **Graphormer / Graphormer3D** | Graph Transformer for 2D molecules and 3D structures | `k3_node.models.graphormer`: `download_graphormer_checkpoint`, `load_graphormer_weights` |
| **GraphGPS** | Hybrid local MPNN + global attention | `k3_node.models.gps_model`: `download_gps_checkpoint`, `load_gps_weights` |
| **GROVER** | Self-supervised molecular message-passing transformer | `k3_node.models.grover`: `download_grover_checkpoint`, `load_grover_weights` |
| **Mole-BERT** | Masked chemical graph pre-training | `k3_node.models.mole_bert`: `download_mole_bert_checkpoint`, `load_mole_bert_weights` |
| **Uni-Mol** | 3D molecular representation and protein-ligand docking | [Bio API](https://anas-rz.github.io/k3-node/api/bio/) |
| **MatGL** (CHGNet, M3GNet, MEGNet, TensorNet, …) | Interatomic potentials and crystal properties | [Materials API](https://anas-rz.github.io/k3-node/api/materials/) |

Step-by-step adaptation to your own data: [Fine-Tuning Recipes](https://anas-rz.github.io/k3-node/guides/finetuning/).

---

## 🗺️ Where to go next

Pick the step that matches where you are:

1. **Try it (2 min):** run the 60-second example above.
2. **Learn it (15 min):** the [Quickstart](https://anas-rz.github.io/k3-node/quickstart/) covers graph data, custom `MessagePassing` layers, training and batching.
3. **Apply it to your problem:** open the [example notebook](https://anas-rz.github.io/k3-node/examples/) closest to your task in Colab.
4. **Bring your own data:** turn a CSV into a graph with the [Tabular-to-Graph ETL guide](https://anas-rz.github.io/k3-node/guides/etl/).
5. **Ship it:** [export to ONNX, TensorRT or TFLite](https://anas-rz.github.io/k3-node/guides/export_and_serving/), or [share on the Hugging Face Hub](https://anas-rz.github.io/k3-node/guides/huggingface_hub/).

---

## 📦 Installation

```bash
pip install k3-node                # core library
pip install "k3-node[examples]"    # + scikit-learn, rdflib, matplotlib for the notebooks
```

Requires Python 3.11+ and one backend installed (`torch`, `jax` or `tensorflow`). Select it before importing:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"   # "torch", "jax" or "tensorflow"
import k3_node
```

---

## 🧪 Running the tests

```bash
pytest k3_node/          # unit tests (run in CI on every backend)
pytest tests_training/   # each layer's weights learn (slower, not in CI)
pytest tests_reference/  # numerical parity against PyTorch reference implementations
```

---

## 🤝 Contributing and community

K3-Node is built in the open, and it improves when people use it on real problems.

- ⭐ **Star the repo** if K3-Node saved you a rewrite. It helps other researchers find it.
- 🐛 **Found a mismatch or a bug?** [Open an issue](https://github.com/anas-rz/k3-node/issues). Parity bugs get priority.
- 🧩 **Missing a layer or model?** Check [Checklist.md](Checklist.md), then open an issue or PR.
- 📝 **Using K3-Node in a paper or product?** Let us know in an issue. We'd love to link to it.

---

## Acknowledgements

K3-Node stands on the shoulders of [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), whose API it follows; [Spektral](https://github.com/danielegrattarola/spektral) and [StellarGraph](https://github.com/stellargraph/stellargraph), whose architectures it incorporates; and the authors of GraphMAE2, Graphormer, GraphGPS, GROVER, Mole-BERT, Uni-Mol and MatGL, whose released checkpoints it loads.

## License

MIT. See [LICENSE](LICENSE).
