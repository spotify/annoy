# Annoy

[English](README.rst) · 简体中文

![Annoy 空间划分示意图](ann.png)

[![构建状态](https://github.com/spotify/annoy/actions/workflows/ci.yml/badge.svg)](https://github.com/spotify/annoy/actions)

Annoy（[Approximate Nearest Neighbors](https://en.wikipedia.org/wiki/Nearest_neighbor_search#Approximate_nearest_neighbor) Oh Yeah）用来查找向量空间中离查询点最近的一组点。它用 C++ 编写，提供 Python 接口。索引可以保存为只读文件，多个进程通过[内存映射](https://en.wikipedia.org/wiki/Mmap)共享同一份数据。

## 安装

Python 用户可以从 [PyPI](https://pypi.org/project/annoy/) 安装最新版：

```sh
pip install --user annoy
```

在 C++ 项目中，克隆仓库后引入头文件 `#include "annoylib.h"` 即可。

## 为什么用 Annoy？

在近似最近邻检索的基准测试中，Annoy 的速度接近表现最快的几个库。它的一个实用之处是可以直接把静态文件当索引。比如，有多个 CPU 进程负责查询时，只要构建一次索引，每个进程就能映射同一个文件，随即开始查询。索引文件也可以分发到生产环境，或随 Hadoop 作业一起使用。Annoy 会尽量压低内存开销，索引本身也比较小。

[Spotify](https://www.spotify.com/) 用它做音乐推荐。经过矩阵分解，每位用户和每首歌都可以用一个 *f* 维向量表示。查找相似用户或歌曲就成了最近邻搜索问题。曲库里有数百万首歌，高维向量的内存占用是选择索引时的重要考量。

Annoy 最早是 [Erik Bernhardsson](https://www.erikbern.com) 在 Spotify 的 [Hack Week](http://labs.spotify.com/2013/02/15/organizing-a-hack-week/) 花几个下午写出来的。

## 主要特性

- 支持[欧氏距离](https://en.wikipedia.org/wiki/Euclidean_distance)、[曼哈顿距离](https://en.wikipedia.org/wiki/Taxicab_geometry)、基于[余弦相似度](https://en.wikipedia.org/wiki/Cosine_similarity)的角距离、[汉明距离](https://en.wikipedia.org/wiki/Hamming_distance)和[内积](https://en.wikipedia.org/wiki/Dot_product)检索。
- 对非零向量，Annoy 的角距离等于两个向量分别归一化后的欧氏距离，即 `sqrt(2 - 2 * cos(u, v))`。
- 维数较低时（例如低于 100 维）效果通常更好。根据项目作者的经验，到 1,000 维时仍可能有不错的表现。
- 内存占用小，多个进程可共享索引。建树和查询分开进行，树建好后索引就固定下来。
- 提供原生 Python 接口。当前测试版本见[项目 CI 配置](.github/workflows/ci.yml)。
- 数据集比内存大时也可以直接在磁盘上建索引。此功能由 [Rene Hollander](https://github.com/ReneHollander) 贡献。

## Python 示例

```python
from annoy import AnnoyIndex
import random

f = 40  # 每个向量有 40 维
t = AnnoyIndex(f, 'angular')
for i in range(1000):
    v = [random.gauss(0, 1) for z in range(f)]
    t.add_item(i, v)

t.build(10)  # 建 10 棵树
t.save('test.ann')

# 在另一个进程中也可以这样读取索引
u = AnnoyIndex(f, 'angular')
u.load('test.ann')
print(u.get_nns_by_item(0, 1000))  # 查询离第 0 项最近的 1000 项
```

条目 ID 使用非负整数。Annoy 按 `max(id) + 1` 分配空间，最好从 0 开始连续编号。如果业务上用的是字符串或稀疏的数字 ID，可以另外维护一张映射表。

## Python API

| 调用 | 用法 |
| --- | --- |
| `AnnoyIndex(f, metric)` | 创建可读写的索引，向量维数为 `f`。`metric` 可取 `angular`、`euclidean`、`manhattan`、`hamming` 或 `dot`。 |
| `a.add_item(i, v)` | 加入编号为 `i` 的向量 `v`。索引按最大的编号分配空间。 |
| `a.build(n_trees, n_jobs=-1)` | 构建含 `n_trees` 棵树的索引。增加树的数量通常能提高检索精度。建好后不能再添加条目。`n_jobs` 是建树线程数，默认使用全部 CPU 核心。 |
| `a.save(fn, prefault=False)` | 把索引写入文件，再映射该文件供查询。保存后不能再添加条目。 |
| `a.load(fn, prefault=False)` | 将磁盘上的索引映射到内存。默认按需读页。在支持的平台上，传入 `prefault=True` 可用 `MAP_POPULATE` 提前读入整个索引。 |
| `a.unload()` | 卸载当前索引。 |
| `a.get_nns_by_item(i, n, search_k=-1, include_distances=False)` | 查找离条目 `i` 最近的 `n` 项，返回 ID 列表。`search_k` 控制搜索时检查的节点数，默认取 `n_trees * n`。传入 `include_distances=True` 会返回一对列表，分别包含 ID 和一一对应的距离。 |
| `a.get_nns_by_vector(v, n, search_k=-1, include_distances=False)` | 用向量 `v` 查询最近邻，其余参数和返回值同上。 |
| `a.get_item_vector(i)` | 取出之前加入的第 `i` 个条目的向量。 |
| `a.get_distance(i, j)` | 返回条目 `i` 和 `j` 的距离。2016 年 8 月以前的版本返回距离的平方。 |
| `a.get_n_items()` | 返回索引中的条目数。 |
| `a.get_n_trees()` | 返回树的数量。 |
| `a.on_disk_build(fn)` | 在添加条目之前调用，指定直接在哪个文件上构建索引。建好后即可使用该文件。 |
| `a.set_seed(seed)` | 设置建树用的随机数种子。请在添加条目之前调用，建树或加载索引后再设就没有效果了。 |

调用方需自行检查输入值的范围。C++ API 的用法与 Python 类似，引入 `annoylib.h` 即可使用。

## 如何权衡精度、速度和内存？

主要看两个参数：

- **建多少棵树（`n_trees`）**。树越多，索引通常越准确，构建时间和磁盘占用也随之增加。可以按内存预算选择树的数量。
- **查询时检查多少个节点（`search_k`）**。检查得越多，越有机会找到真正的最近邻，查询耗时也越长。可以按单次查询的时间预算调整。

默认的搜索预算是 `n * n_trees`，其中 `n` 是要找的近邻数。显式指定 `search_k` 后，两个参数大致可以独立调整。比如，固定搜索预算再增加树的数量，查询耗时通常不会有太大变化。

加载时也有取舍。`load` 和 `save` 默认使用 `prefault=False`，搜索碰到哪些页，系统才从磁盘读入并缓存哪些页。这样启动快、内存和磁盘 I/O 开销小，但头几次查询可能较慢。索引远大于可用内存、加载后只查几次，或查询只涉及索引的一小部分时，按需读取尤其合适。在支持预读的平台上，可以用 `prefault=True` 把这部分开销提前到加载阶段。

## 工作原理

Annoy 用[随机投影](https://en.wikipedia.org/wiki/Locality-sensitive_hashing#Random_projection)来建树。在每个中间节点，从当前点集中随机取两个点，用到这两点等距的超平面把空间一分为二。重复建树 *k* 次便得到一片森林。树的数量可以根据所需的精度和速度来选。

[Martin Aumüller](https://github.com/maumueller) 贡献的汉明距离实现将数据打包成 64 位整数，用内置的位计数指令加速计算。建树时沿坐标轴划分空间。

[Peter Sobot](https://github.com/psobot) 和 [Pavel Korobov](https://github.com/pkorobov) 贡献了内积检索。他们采用微软研究院 [Bachrach 等人 2014 年发表的方法](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/XboxInnerProduct.pdf)，把内积搜索转换为更便于查询的余弦相似度搜索。

## 其他语言与资源

- R：[Dirk Eddelbuettel](https://github.com/eddelbuettel) 的 [RcppAnnoy](http://dirk.eddelbuettel.com/code/rcpp.annoy.html)。
- Java：[Andy Sloane](https://github.com/a1k0n) 的 [annoy-java](https://github.com/spotify/annoy-java) 支持只读索引和余弦检索。
- Scala：[Pishen Tsai](https://github.com/pishen) 的 [annoy4s](https://github.com/pishen/annoy4s) 通过 JNA 调用 C++ 库。[Min-Seok Kim](https://github.com/mskimm) 另有一份 [Scala 实现](https://github.com/mskimm/ann4s)。
- Ruby：[Atsushi Tatsuma](https://github.com/yoshoku) 的 [annoy.rb](https://github.com/yoshoku/annoy.rb)。
- Go：[Taneli Leppä](https://github.com/rosmo) 提供了[实验性支持](README_GO.rst)。
- Lua：[Boris Nagaev](https://github.com/starius) 编写的 [Lua 绑定](README_Lua.md)。
- Node.js：[Jim Kang](https://github.com/jimkang) 在 2016 年 Spotify Hack Week 期间开始开发的 [annoy-node](https://github.com/jimkang/annoy-node)。
- Rust：[hanabi1224](https://github.com/hanabi1224) 的 [RuAnnoy](https://github.com/hanabi1224/RuAnnoy) 支持读取索引，还提供 .NET、JVM 和 Dart 的只读绑定。
- [纽约机器学习聚会的演讲](http://www.slideshare.net/erikbern/approximate-nearest-neighbor-methods-and-vector-models-nyc-ml-meetup)介绍了 Annoy。
- Linux、macOS 和 Windows 用户还可以安装 [conda 包](https://anaconda.org/conda-forge/python-annoy)。
- [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) 比较了多种近似最近邻库。Annoy 在要求较高精度时尤其有竞争力。

[![GloVe 100 维向量上的角距离检索基准](https://raw.githubusercontent.com/erikbern/ann-benchmarks/main/results/glove-100-angular.png)](https://github.com/erikbern/ann-benchmarks)

## 源码与测试

Annoy 核心用 C++ 编写，为了节省内存和加快检索，个别地方用了些不太直观的优化。Windows 支持得益于 [Qiang Kou](https://github.com/thirdwing) 和 [Timothy Riley](https://github.com/tjrileywisc) 的贡献。

在仓库根目录运行以下命令即可执行 Python 测试。测试会下载实际数据集，跑完需要几分钟。

```sh
pip install . h5py numpy pytest
pytest -v
```

## 交流

欢迎到 [annoy-user 邮件组](https://groups.google.com/group/annoy-user)提问或交流。作者的 Twitter 账号是 [@fulhack](https://twitter.com/fulhack)。
