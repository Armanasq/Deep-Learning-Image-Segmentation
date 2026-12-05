# COCO image segmentation tutorials

Examples of reading COCO annotations, exploring object categories, constructing segmentation masks and preparing image/mask pairs. The material uses the COCO 2014 instance-annotation format and the Python COCO API.

## Notebooks and source

| Material | Purpose |
|---|---|
| [Dataset tutorial](coco-dataset-tutorial.ipynb) | Annotation exploration and dataset construction |
| [Image segmentation](coco-image-segmentation.ipynb) | Segmentation examples |
| [COCO dataset notebook](COCO/COCO-Dataset.ipynb) | Additional dataset exploration |
| [PyCOCO notebook](COCO/PyCOCO.ipynb) | COCO API examples |
| [Python export](coco-dataset-tutorial.py) | Historical notebook export; contains IPython-specific commands |

## Data and environment

Obtain the images and instance annotations from the [official COCO website](https://cocodataset.org/#download). The examples expect a directory containing train2014, val2014 and annotations, with files such as instances_val2014.json. Set dataDir and dataType in the notebook to the corresponding local paths. The original Kaggle mount is not available in a standard local environment.

```sh
git clone https://github.com/Armanasq/Deep-Learning-Image-Segmentation.git
cd Deep-Learning-Image-Segmentation
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyter pycocotools numpy scipy matplotlib seaborn scikit-image opencv-python
jupyter notebook coco-dataset-tutorial.ipynb
```

The Python export is not a standalone CLI; it calls get_ipython() and contains inline installation commands. Use the notebooks for interactive execution, inspecting dependency cells before running them. The original notebook's exact environment has not been reconstructed.

## Mask and split conventions

The annotation JSON provides image IDs, category IDs, bounding boxes and polygon or RLE segmentation representations. Category IDs are not necessarily contiguous indices. Use COCO's annToMask rather than assuming every segmentation has a polygon representation.

When producing training data, specify whether masks represent instances or semantic classes, including the treatment of overlap, crowd regions and background. Keep source image IDs through the split; multiple crops or annotations of one image should not straddle independent train and validation sets.

The repository illustrates data preparation and visualization. It is not a validated segmentation model release or a benchmark submission. COCO images and annotation data are governed by their own terms. No standalone licence is currently supplied for this repository.

## Author and maintainer

**Arman Asgharpoor Golroudbari**

[ORCID](https://orcid.org/0000-0001-6271-4533) · [Google Scholar](https://scholar.google.com/citations?user=IlAgF9UAAAAJ) · [Academic website](https://armanasq.github.io/) · [GitHub](https://github.com/Armanasq) · [Academic email](mailto:A.Asgharpoor@ut.ac.ir)

## Citation

Cite the tutorial when reusing its material or implementation. Cite the original COCO dataset and relevant tools separately. Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

```bibtex
@misc{asgharpoor2026cocotutorials,
  author = {Asgharpoor Golroudbari, Arman},
  title = {{COCO Image Segmentation Tutorials}},
  year = {2026},
  url = {https://github.com/Armanasq/Deep-Learning-Image-Segmentation},
  note = {Educational notebooks; specify the revision used}
}
```
