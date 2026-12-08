import mlflow.pyfunc

from src.predict import predict


class ChurnModel(mlflow.pyfunc.PythonModel):

    def __init__(self, model_bundle):
        self.model_bundle = model_bundle

    def predict(self, context, model_input):
        return predict(model_input, self.model_bundle)