# Verified Paws

A fundraising tool for pet rescuers, built for the Kaggle hackathon *PetFinder.my - AI Fur Good*.
Not affiliated with or endorsed by PetFinder.my or Kaggle.

A rescuer starts an appeal for a pet. The app:

1. checks that the photo shows a cat or a dog,
2. checks that the photo is not copied from someone else's appeal, even if cropped, mirrored or captioned,
3. suggests a fundraising goal from how long similar pets typically wait for a home,
4. publishes clean appeals with an "Original photo" badge and a donation page.

**This is a demo. All appeals are examples and all payments are simulated. Nothing is charged.**

## Run it

    pip install -r requirements.txt
    streamlit run app.py

## Files

| File | What it is |
|---|---|
| `app.py` | the screens |
| `checker.py` | copy check: perceptual hash + SIFT keypoints with RANSAC |
| `petcheck.py` | cat-or-dog check, reads `pet_model.onnx` |
| `need.py` | days-in-care estimate, reads `need_model.json` |
| `pet_model.onnx` | pretrained MobileNetV3-small (ImageNet weights from torchvision), exported to ONNX |
| `need_model.json` | logistic regression coefficients, trained in the Kaggle notebook |
| `library/` | example photos "already used in other appeals" |
| `samples/` | one example photo for the "Honest new photo" button |
| `.streamlit/config.toml` | limits uploads to 8 MB |

All thresholds and both model files come from the public Kaggle notebook linked in the writeup, where they are validated.

## Data and credits

- **No PetFinder.my competition data is in this repository or shown in the demo**, and the live PetFinder.my site is never queried.
- The example photos in `library/` and `samples/` are from the
  [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi, Vedaldi, Zisserman, Jawahar),
  available under the Creative Commons Attribution-ShareAlike 4.0 International License.
  Copyright of each image remains with its original owner.

## Known limits

- Appeals live only for one browser session (demo).
- A different photo taken in the same spot as an existing one can be flagged; that case goes to a person, not an automatic block.
- The days-in-care number is a typical value for similar pets, not a forecast for one animal.
- Limits are per visit only (15 checks, 8 MB per photo).
