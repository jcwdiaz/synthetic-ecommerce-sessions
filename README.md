# Synthetic E-Commerce Sessions with a Conditional VAE and WGAN-GP

Can a generative model create realistic online shopping sessions? This project trains two of them, a conditional variational autoencoder (VAE) and a conditional Wasserstein GAN with gradient penalty (WGAN-GP), and tests whether the synthetic data is useful for predicting purchases and private enough to share.

I built this as the final project for my Generative AI course in the M.S. in Applied AI & IoT at Florida International University. The idea comes from my years managing e-commerce for a tire and wheel retailer, where spotting likely buyers mattered and customer data was hard to share.

## Main results

All scores are for a random forest predicting purchases, tested on the same 2,441 real sessions (average of 3 runs).

| Training data | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| Real data (baseline) | 0.673 | 0.931 | 0.749 |
| Real data with class weights | 0.684 | 0.932 | 0.743 |
| Real data + SMOTE-NC | 0.685 | 0.926 | 0.701 |
| Real data + GAN buyers | 0.682 | 0.928 | 0.730 |
| Real data + VAE buyers | 0.676 | 0.926 | 0.693 |
| **GAN data only** | 0.662 | **0.906** | 0.705 |
| VAE data only | 0.674 | 0.884 | 0.607 |

- **The GAN data can stand in for real data.** A model trained only on GAN sessions kept 97% of the real-data ROC-AUC.
- **The synthetic data did not fix class imbalance.** Adding synthetic buyers barely changed F1, and simple class weights did just as well.
- **The GAN was more realistic than the VAE**, but not perfect. A classifier could still tell its sessions from real ones (detection AUC 0.94, where 0.5 would be indistinguishable).
- **The GAN did not appear to copy customers.** Its synthetic buyers were no closer to the training data than unseen real buyers were. This is a practical check, not a formal privacy guarantee.

![Real and synthetic distributions](images/real_vs_synthetic.png)

![ROC and precision-recall curves](images/roc_pr_curves.png)

## Data

[Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q) by C. O. Sakar and Y. Kastro, UCI Machine Learning Repository (2018). It has 12,330 browsing sessions, and 15.5% of them end in a purchase. A copy is included here as `online_shoppers_intention.csv`.

## Files

- `synthetic_ecommerce_sessions.ipynb`: all the code, with saved results and charts
- `paper.pdf`: the full write-up
- `online_shoppers_intention.csv`: the dataset

## How to run it

The easiest way is Google Colab with a T4 GPU. Open the notebook, upload the CSV when asked, and run all cells.

To run it on your own computer, put the CSV in the same folder as the notebook, then:

```
pip install -r requirements.txt
jupyter notebook synthetic_ecommerce_sessions.ipynb
```

## Tools

Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, Pandas, NumPy, Matplotlib

Built with AI assistance (Claude).

## Author

Juan-Carlos Diaz | [LinkedIn](https://linkedin.com/in/jcwonder)
