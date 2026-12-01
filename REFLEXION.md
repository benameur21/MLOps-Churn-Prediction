## **Reflection — TP2**

**1. Which of the three models is the best? Can we prove it?**

The best model is the one that gives the best results based on evaluation metrics such as accuracy, precision, recall and F1-score. However, I cannot prove which model is the best because I did not use a tool to track and compare all the experiments.

**2. Can we retrieve exactly the model from Trial 1?**

No, because I saved all three models using the same filename `model.pkl`. Each new experiment overwrote the previous model. I can retrieve the previous code using Git, but not the exact trained model.

**3. Can a classmate reproduce our work on another machine?**

Yes, my classmate can clone my GitHub repository and get the code and dataset. However, they need to create a new virtual environment, install the required libraries and train the model again because `venv/` and `model.pkl` are not included in the repository.