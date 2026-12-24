# SmartFridge Lite

**What's for Dinner? Using Object Detection to Recognise Ingredients in Fridges for Recipe Recommendation**

SmartFridge Lite takes a photo of a fridge or cupboard and lists the ingredients in it, so that recipes can be matched to what is already at home. It recognises 45 ingredients (for example milk, egg and tomato) and is small enough to run on a phone: the models are about 100 MB together.

A group project for the machine learning course at Uppsala University, by Thauri Dattadeen, Isac Kanon and Julius Searancke.

## How it works

```
Fridge or cupboard photo
     |
     v
[1] Object detector         --> boxes around anything food- or container-like
     |
     v
Cut each box out as a crop
     |
     v
[2] Vision encoder          --> one embedding per crop
     |
     v
[3] Classifier head         --> an ingredient or "other", with a probability
     |
     v
Ingredient list --> match to recipes
```

| Part | What it is |
|---|---|
| 1. Object detector | An open-vocabulary detector, steered by text prompts | 
| 2. Vision encoder | The image half of a compact vision-language model, built from convolution and attention layers |
| 3. Classifier head | A classifier on top of the embeddings | 


## Status

- Done: the detector, the encoder and the training of the head.
- Not built yet: naming the boxes of a fridge photo with the head, the image with labelled boxes, and
  the recipe matching.

## What is in this repository

```
├── train/
│   ├── model_training_main.ipynb      the full training: photos -> embeddings -> head
│   ├── cloning_and_retraining.ipynb   trains the head again from the published embeddings
│   ├── encoder_extraction.py          makes the encoder file from the published model
│   └── dataset_condensed.csv          the 45 classes and the number of training photos of each
├── models/
│   ├── detector.pt                    the object detector
│   ├── encoder.safetensors            the vision encoder: the image half, at half precision
│   ├── encoder.json                   the layout of the encoder
│   └── head.npz                       the trained classifier head
└── requirements.txt                   the Python libraries used
```

One file is too large for the repository and is on the [Releases page](https://github.com/smartfridge-lite/fridge-to-recipe/releases):

| File | What it is |
|---|---|
| `embeddings.npz` | The embedding and class id of every training and validation crop |

## Train the head yourself

Open `train/cloning_and_retraining.ipynb` in Google Colab or Jupyter and run both cells. It downloads
`embeddings.npz`, fits the head (about a minute) and prints the share of validation crops it names
correctly, which should be about 0.90.

No photos are needed for this. The training photos are not published (see below), so the embeddings
are what makes the training repeatable.

`train/model_training_main.ipynb` shows how the embeddings were made. It needs the training photos, so it is here
to be read, not run.

## The data

The head was trained on about 130,000 labelled photos: 98,000 of the 45 ingredients and 32,000 of
other products ("other"). `train/dataset_condensed.csv` gives the number per class.

- Every training crop is embedded twice, once sharp and once shrunk to a 56 px short side, because
  items in a fridge photo are small and blurry.
- Training and validation are split by product.
- The photos belong to their sources and are not redistributed here.

## Limits

- Nearly all training photos are clean product photos; none shows an item inside a fridge. Real
  fridges are cluttered and unevenly lit, and the model is less accurate there than on the
  validation crops.
- Some fresh-produce classes have few photos (spring onion 19, celery 88, lime 130) and are unreliable.
- Products that look like a class but are not one, such as sour cream next to cream and yogurt, are
  the most common mistake.
