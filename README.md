# K-Nearest Neighbors from Scratch (MNIST)

Implementation of a **K-Nearest Neighbors (KNN)** classifier using only **NumPy and Pandas**, applied to the MNIST handwritten digit dataset.  

## Features
- Classifies MNIST digits (0–9)
- Euclidean distance metric
- Accuracy evaluation on a dev split
- From-scratch implementation without ML libraries

## Setup
python3 -m venv .venv  
source .venv/bin/activate  
pip install -r requirements.txt  

## Usage
Place your `train.csv` file in this folder (not included in repo).  
Then run:  
python knn.py  

## Example Accuracy
Accuracy: ~0.52 on MNIST dev split  

## Related Work
This project was part of my **Matura Thesis** on handwritten digit recognition.  
[Read the thesis (PDF)](https://github.com/MaelvonBueren/matura-thesis/blob/main/HandwrittenDigitRecognition.pdf)
