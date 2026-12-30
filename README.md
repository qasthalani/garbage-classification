# Garbage Image Classification with MobileNetV2

A web app that classifies a photo of waste into **Organic**, **Inorganic**, or **Hazardous (B3)**. B3 is the Indonesian term for hazardous and toxic materials.

**Live demo:** https://garbage-classification-a2y8xqd9c7tpvcbm4ktjsq.streamlit.app/

> The app may go to sleep when it has had no visitors for a while. Click the wake-up button and wait for it to start.

## Features
- Upload a photo or take one with your camera
- Probability score for each class
- Hazardous waste warning when the B3 probability is 30% or higher
- "Not sure" notice when the highest probability is below 70% and no B3 warning applies

## Dataset
Images were collected through web scraping (`ddgs` library) using Indonesian and English keywords. Broken, very small, and duplicate images were removed automatically, followed by a manual review.

| Class (label) | Examples | Images |
|---|---|---|
| Organic (`organik`) | Fruit peels, vegetable scraps, food waste | 227 |
| Inorganic (`anorganik`) | Plastic bottles, cans, cardboard | 235 |
| Hazardous (`b3`) | Used batteries, fluorescent lamps, aerosol cans | 231 |
| **Total** | | **693** |

Stratified split (seed 42): 485 training, 104 validation, and 104 test images. The images are not included in this repository.

## Model
- Input size 224 × 224, with `preprocess_input` built into the model
- Augmentation: random horizontal flip, rotation, zoom, and contrast
- MobileNetV2 pretrained on ImageNet, Dropout 0.3, and a 3-class softmax layer
- Class weights to balance the classes
- Stage 1 (feature extraction): frozen base model, learning rate 1e-3
- Stage 2 (fine-tuning): last 30 layers unfrozen, learning rate 1e-5
- EarlyStopping and ReduceLROnPlateau

## Results
Test accuracy: **90.4%** (104 images)

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| Inorganic | 0.842 | 0.889 | 0.865 | 36 |
| Hazardous (B3) | 0.906 | 0.853 | 0.879 | 34 |
| Organic | 0.971 | 0.971 | 0.971 | 34 |

These metrics use the class with the highest probability. The app's 30% B3 warning threshold is not reflected in them.

## Run Locally
Requires Python 3.13. Clone this repository, then run this inside the project folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```
├── app.py               # Streamlit app
├── model_sampah.keras   # Trained model
├── requirements.txt     # Dependencies
└── README.md
```

## Limitations
- The dataset is small and comes from web images, so real-world photos may give different results.
- The model only knows three classes, so photos that don't show waste are still assigned to one of them.
- Predictions are a decision aid only. Always double-check items that could be hazardous.

## Future Improvements
- Collect more real-world photos, especially of hazardous and inorganic waste
- Test the model on self-taken photos

## Author
**Nabilah Yasmin Qasthalani**
[[Linkedin](https://www.linkedin.com/in/qasthalani/)]
