# K3-Node

<p align="center">
  <img src="images/logo.png" alt="K3-Node Logo" width="200"/>
</p>

<p align="center" markdown>
**Write your graph neural network once. Train it on PyTorch, TensorFlow or JAX, and ship it anywhere.**
</p>

<p align="center">
  <a href="https://pypi.org/project/k3-node/"><img src="https://img.shields.io/pypi/v/k3-node.svg" alt="PyPI"></a>
  <a href="https://github.com/anas-rz/k3-node/stargazers"><img src="https://img.shields.io/github/stars/anas-rz/k3-node?style=social" alt="GitHub stars"></a>
  <a href="https://github.com/anas-rz/k3-node/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Backends-TensorFlow%20%7C%20PyTorch%20%7C%20JAX-blueviolet" alt="Backends">
</p>

---

You found the right GNN paper, but the reference code is in PyTorch Geometric and your stack runs on JAX or TensorFlow. Rewriting layers by hand is slow, and you can't be sure the numbers still match.

**K3-Node** is a graph neural network library built natively on **Keras 3**. It follows PyTorch Geometric's public API, and the same code runs unchanged on all three backends. Every model is a plain `keras.Model`, so `compile`, `fit`, callbacks and distribution work as you'd expect.

---

## ⚡ Your first GNN in 60 seconds

=== "PyTorch"

    ```bash
    pip install k3-node torch
    export KERAS_BACKEND=torch
    ```

=== "JAX"

    ```bash
    pip install k3-node "jax[cpu]"
    export KERAS_BACKEND=jax
    ```

=== "TensorFlow"

    ```bash
    pip install k3-node tensorflow
    export KERAS_BACKEND=tensorflow
    ```

```python
from k3_node.datasets import Planetoid
from k3_node.tasks import NodeClassifier

cora = Planetoid("data/Planetoid", name="Cora")[0]

clf = NodeClassifier(backbone="gcn", hidden_channels=64, num_layers=2, dropout=0.5)
clf.fit(cora, epochs=100, lr=0.01)
print(clf.evaluate(cora, mask="test_mask"))
```

That's a trained GNN in five lines. Switch the tab, re-run, and get the same model on a different framework.

!!! tip "Ready for more control?"
    The [Quickstart](quickstart.md) shows how to write your own layers with `MessagePassing`, build models from 65 convolution layers, and train with `model.fit`.

---

## 🎁 What you get

<div class="grid cards" markdown>

-   :material-layers-triple:{ .lg .middle } **Every layer you need**

    ---

    65 convolutions, 31 pooling, 26 aggregation and 11 normalization operators at PyTorch Geometric parity.

    [:octicons-arrow-right-24: Convolution layers](api/conv.md)

-   :material-brain:{ .lg .middle } **Pre-trained foundation models**

    ---

    GraphMAE2, Graphormer, GraphGPS, GROVER, Mole-BERT, Uni-Mol and MatGL, loaded from the authors' official checkpoints.

    [:octicons-arrow-right-24: Pre-trained models](api/pretrained.md)

-   :material-rocket-launch:{ .lg .middle } **Five-line training**

    ---

    Scikit-learn-style `NodeClassifier`, `GraphClassifier`, `LinkPredictor` and more pick the loss, readout and metrics for you.

    [:octicons-arrow-right-24: Task APIs](guides/tasks.md)

-   :material-notebook-multiple:{ .lg .middle } **93 runnable notebooks**

    ---

    One click to open in Colab: node, link and graph tasks, molecules, point clouds, knowledge graphs and large-graph training.

    [:octicons-arrow-right-24: Examples](examples/index.md)

-   :material-table-arrow-right:{ .lg .middle } **Your data, as a graph**

    ---

    Turn a CSV, DataFrame or multi-table database into `Data` / `HeteroData` with `TableToGraph`.

    [:octicons-arrow-right-24: ETL guide](guides/etl.md)

-   :material-package-variant-closed:{ .lg .middle } **Ready for production**

    ---

    Export to ONNX, TensorRT or TFLite, serve with `ONNXModel`, and share on the Hugging Face Hub.

    [:octicons-arrow-right-24: Export & serving](guides/export_and_serving.md)

</div>

All of it is MIT-licensed.

---

## ✅ Why you can trust the numbers

- **1,100+ unit tests** run in CI on **every backend**: PyTorch, TensorFlow and JAX.
- **Reference parity tests** compare outputs against PyTorch Geometric, MatGL and Uni-Mol, and against the original authors' checkpoints.
- **Training tests** confirm that each layer's weights actually learn.
- **Compiled-vs-eager and cross-backend tests** catch bugs that only appear under `jit` or on one framework.

!!! success "Our commitment"
    If a K3-Node layer gives a different result than its PyTorch Geometric counterpart on the same inputs and weights, we treat it as a bug. [Open an issue](https://github.com/anas-rz/k3-node/issues) with a minimal reproduction and it gets fixed.

There's no lock-in: models are standard Keras objects, and an exported ONNX model serves without K3-Node installed. See the [Porting Checklist](checklist.md) for layer-by-layer status.

---

## 🔁 Coming from PyTorch Geometric?

| PyTorch Geometric | K3-Node |
|:---|:---|
| `from torch_geometric.nn import GCNConv` | `from k3_node.layers import GCNConv` |
| `from torch_geometric.nn import global_mean_pool` | `from k3_node.layers import global_mean_pool` |
| `from torch_geometric.data import Data, Batch` | `from k3_node.data import Data, Batch` |
| `from torch_geometric.loader import NeighborLoader` | `from k3_node.loader import NeighborLoader` |
| `from torch_geometric.datasets import Planetoid` | `from k3_node.datasets import Planetoid` |
| `class Net(torch.nn.Module)` + manual loop | `class Net(keras.Model)` + `model.fit(...)` |
| `torch.relu(x)` | `keras.ops.relu(x)` |

The example notebooks follow the architectures of PyG's own examples, so you can compare them side by side. More on backend-agnostic code: [Multi-Backend Guide](backends.md).

---

## 🗺️ Your path

1. **Try it (2 min):** the 60-second example above.
2. **Learn it (15 min):** [Quickstart](quickstart.md).
3. **Apply it:** open the [example](examples/index.md) closest to your problem.
4. **Adapt a foundation model:** [Fine-Tuning Recipes](guides/finetuning.md).
5. **Ship it:** [Export & Serving](guides/export_and_serving.md) or the [Hugging Face Hub](guides/huggingface_hub.md).

---

<p align="center" markdown>
If K3-Node saves you a rewrite, [⭐ star it on GitHub](https://github.com/anas-rz/k3-node) so other researchers can find it.
</p>
