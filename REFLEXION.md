## **Reflection — TP2**

**1. Which of the three models is the best? Can we prove it?**

The best model is the one that gives the best results based on evaluation metrics such as accuracy, precision, recall and F1-score. However, I cannot prove which model is the best because I did not use a tool to track and compare all the experiments.

**2. Can we retrieve exactly the model from Trial 1?**

No, because I saved all three models using the same filename `model.pkl`. Each new experiment overwrote the previous model. I can retrieve the previous code using Git, but not the exact trained model.

**3. Can a classmate reproduce our work on another machine?**

Yes, my classmate can clone my GitHub repository and get the code and dataset. However, they need to create a new virtual environment, install the required libraries and train the model again because `venv/` and `model.pkl` are not included in the repository.


##### TP2 

### **Open Questions**

**1. Which is the best model? Can you prove it?**

The best model is the one with the highest F1-score, while also considering accuracy, precision, and recall. With MLflow, I can compare all experiments using their recorded metrics and identify the best-performing model.

**2. Can you retrieve exactly the model from Experiment 1?**

Yes. MLflow saves each trained model separately as an artifact for each run. I can retrieve the exact model from Experiment 1 using its run ID, even if I have trained other models afterward.

**3. Can a classmate reproduce your work on another machine?**

Yes. A classmate can clone my GitHub repository, install the required libraries using `requirements.txt`, and run the Python scripts. They can also reproduce the experiments and compare the results using MLflow.


| Open question                                               | Answer with MLflow                                                                                                                                                                                                           |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Which is the best model? Can you prove it?**              | Yes — the MLflow interface (or `search_runs`) sorts the runs by F1-score. The results are timestamped and saved.                                                                                                             |
| **Can you retrieve exactly the model from Experiment 1?**   | Yes — `mlflow.sklearn.load_model("runs:/<id>/model")` reloads the model from a specific run.                                                                                                                                 |
| **Can a classmate reproduce your work on another machine?** | Partially — the code (Git), parameters, and library versions (`requirements.txt` from the run) are available. However, reproducing the exact same environment remains a challenge. Docker (TP5–TP6) will address this issue. |



### **Step 10 **

| Open question                                         | Answer using the Model Registry and API                                                                                                   |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **How can we officially designate the model to use?** | Using the `champion` alias: `models:/churn-model@champion` points to the selected version, and we can move it with a single line of code. |
| **How can an application use the model?**             | Through a web request to the API: `POST /predict` with a JSON payload. The response contains the prediction.                              |
| **What happens when we change the champion?**         | We move the alias and restart the API. The API code and client applications do not need to change.                                        |