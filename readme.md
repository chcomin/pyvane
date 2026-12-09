# Python Vascular Network Analysis

[![DOI](https://img.shields.io/badge/DOI-10.1117%2F1.NPh.9.3.031916-blue)](https://doi.org/10.1117/1.NPh.9.3.031916)

![Example](assets/video.gif)

**Py**thon  **Va**scular **Ne**twork Analysis (PyVaNe) is a framework for analysing blood vessel digital images. This includes the segmentation, representation and characterization of blood vessels. The framework identifies 2D and 3D vascular systems and represent them using graphs. The graphs describe the **topology** of the blood vessels, that is, bifurcations and terminations are represented as nodes and two nodes are connected if there is a blood vessel segment between them.

Functions are provided for measuring blood vessel density, number of bifurcation points and tortuosity, but other metrics can be implemented. The created graphs are objects from the [Networkx](https://networkx.org/) libray.

🔴 **PyVaNe is undergoing significant changes.** The examples [2D image](examples/1%20-%20Graph%20creation.ipynb) and [3D stack](examples/2%20-%203D%20Analysis.ipynb) show the current interface.

### Quick start

```python
import pyvane as pv

vol = pv.io.read_czi("stack.czi", channel="488")       # or pv.io.read_image, or pv.Volume(array, spacing)
net = pv.extract(vol)                                   # 2D or 3D: the defaults for the data's dimension
net.measures()                                          # length and branch-point density, radius, tortuosity
net.graph                                               # a networkx MultiGraph
```

`extract` segments the image, skeletonizes the label, builds and refines the graph and measures its edges. Each stage can be replaced (`segmentation=`, `refinement=`, ...), or called on its own: `pv.segment`, `pv.skeletonize`, `pv.graph.build`, `pv.refine`, `pv.metrics.measure_edges`. The configuration used is in `net.config`. [docs/guide.md](docs/guide.md) gives the settings per objective, what each setting trades, and the known limitations.


### 3D Blood Vessel Image

The library works for 2D and 3D blood vessel images but the focus of the library lies on 3D confocal microscopy images, such as this one:

<img src="assets/original.png" width="600" />

### Segmentation

Folder [segmentation](pyvane/segmentation) contains the segmentation routines, aimed at classifying pixels into two categories: blood vessel or background. The image below is a sum projection of a 3D binary image.

<img src="assets/binary.png" width="600" />

### Medial Lines

Folder [skeletonization](pyvane/skeletonization) computes the medial lines of the blood vessels. `skeletonize(image, method=...)` calls one of four methods, all in Python (numba): `"lee"` (default; Lee's directional thinning with the end points preserved, with an `elongation` option for labels taller than wide), `"skimage"` (scikit-image's implementation of Lee's method, which erodes branch ends of even width), `"multiscale"` (the salient skeleton: a branch is kept when it protrudes beyond its parent's scaled ball) and `"palagyi_kuba"` (Palágyi and Kuba's 6-subiteration parallel thinning, formerly pyvane's C library). Each method also has its own entry point, e.g. `skeletonize_lee`.

<img src="assets/skeleton.png" width="600" />

### Blood Vessel Reconstruction

Having the binary image and the medial lines, a model of the blood vessels surface can be generated:

<img src="assets/reconstructed.png" width="600" />

### Graph Generation and Adjustment

Folder [graph](pyvane/graph) contains a robust procedure for creating the graph and removing some artifacts such as small branches generated from the skeleton.

<img src="assets/graph.png" width="600" />

### Measurements

Functions inside [metrics](pyvane/metrics) implement some basic blood vessel measurmeents.


### Dependencies (version)
* Python (3.13)
* scipy (1.13.0)
* numpy (1.26.4)
* networkx (3.3)
* matplotlib (3.8.4)
* natsort (8.4.0)
* scikit-image (0.22.0)
* python-igraph (0.11.4) - optional

### Citation & Paper

Our paper is available [here](https://doi.org/10.1117/1.NPh.9.3.031916).

Here is the full citation in BibTeX format:

```bibtex
@article{freitas2022unbiased,
  title={Unbiased analysis of mouse brain endothelial networks from two-or three-dimensional fluorescence images},
  author={Freitas-Andrade, Moises and Comin, Cesar H and da Silva, Matheus Viana and Costa, Luciano da F and Lacoste, Baptiste},
  journal={Neurophotonics},
  volume={9},
  number={3},
  pages={031916--031916},
  year={2022},
  doi={10.1117/1.NPh.9.3.031916}
}
```


PyVaNe has been used in the following publications:

* Viana da Silva, M., de Carvalho Santos, N., Ouellette, J., Lacoste, B., & Comin, C. H. (2025). A new dataset for measuring the performance of blood vessel segmentation methods under distribution shifts. Plos one, 20(5), e0322048.
* Ouellette, J., Warsi, S., Romero, P., Khare, P., Naz, S., Aubert-Tandon, L., Pileggi, C., Yandiev, S., Freitas-Andrade, M., Comin, C.H. and Harper, M.E., 2025. Purinergic receptor activation rectifies autism-associated endothelial dysfunction. **Journal of Cerebral Blood Flow and Metabolism**, p. 262-262.
* Freitas-Andrade, M., Comin, C.H., Van Dyken, P., Ouellette, J., Raman-Nair, J., Blakeley, N., Liu, Q.Y., Leclerc, S., Pan, Y., Liu, Z. and Carrier, M., 2023. Astroglial Hmgb1 regulates postnatal astrocyte morphogenesis and cerebrovascular maturation. **Nature Communications**, 14(1), p.4965.
* Lithopoulos, M.A., Toussay, X., Zhong, S., Xu, L., Mustafa, S.B., Ouellette, J., Freitas-Andrade, M., Comin, C.H., Bassam, H.A., Baker, A.N. and Sun, Y., 2022. Neonatal hyperoxia in mice triggers long-term cognitive deficits via impairments in cerebrovascular function and neurogenesis. **The Journal of Clinical Investigation**, 132(22).
* Freitas-Andrade, M., Comin, C.H., da Silva, M.V., Costa, L.D.F. and Lacoste, B., 2022. Unbiased analysis of mouse brain endothelial networks from two-or three-dimensional fluorescence images. **Neurophotonics**, 9(3), pp.031916-031916.
* Bordeleau, M., Comin, C.H., Fernández de Cossío, L., Lacabanne, C., Freitas-Andrade, M., González Ibáñez, F., Raman-Nair, J., Wakem, M., Chakravarty, M., Costa, L.D.F. and Lacoste, B., 2022. Maternal high-fat diet in mice induces cerebrovascular, microglial and long-term behavioural alterations in offspring. **Communications Biology**, 5(1), p.26.
* McDonald, Matthew W., Matthew S. Jeffers, Lama Issa, Anthony Carter, Allyson Ripley, Lydia M. Kuhl, Cameron Morse et al. "An Exercise Mimetic Approach to Reduce Poststroke Deconditioning and Enhance Stroke Recovery." **Neurorehabilitation and Neural Repair** 35, no. 6 (2021): 471-485.
* Ouellette, Julie, Xavier Toussay, Cesar H. Comin, Luciano da F. Costa, Mirabelle Ho, María Lacalle-Aurioles, Moises Freitas-Andrade et al. "Vascular contributions to 16p11. 2 deletion autism syndrome modeled in mice." **Nature Neuroscience** 23, no. 9 (2020): 1090-1101.
* Boisvert, Naomi C., Chet E. Holterman, Jean-François Thibodeau, Rania Nasrallah, Eldjonai Kamto, Cesar H. Comin, Luciano da F. Costa et al. "Hyperfiltration in ubiquitin C-terminal hydrolase L1-deleted mice." **Clinical Science** 132, no. 13 (2018): 1453-1470.
* Gouveia, Ayden, Matthew Seegobin, Timal S. Kannangara, Ling He, Fredric Wondisford, Cesar H. Comin, Luciano da F. Costa et al. "The aPKC-CBP pathway regulates post-stroke neurovascular remodeling and functional recovery." **Stem cell reports** 9, no. 6 (2017): 1735-1744.
* Kur, Esther, Jiha Kim, Aleksandra Tata, Cesar H. Comin, Kyle I. Harrington, Luciano da F Costa, Katie Bentley, and Chenghua Gu. "Temporal modulation of collective cell behavior controls vascular network topology." **Elife** 5 (2016): e13212.
* Lacoste, Baptiste, Cesar H. Comin, Ayal Ben-Zvi, Pascal S. Kaeser, Xiaoyin Xu, Luciano da F. Costa, and Chenghua Gu. "Sensory-related neural activity regulates the structure of vascular networks in the cerebral cortex." **Neuron** 83, no. 5 (2014): 1117-1130.

