import joblib
import numpy as np
import pandas as pd


class AIInference:
    def __init__(
        self,
        classifier_path="./model/mlp_classifier_zscore.joblib",
        regressor_path="./model/mlp_regressor_zscore.joblib"
    ):
        self.classifier = joblib.load(classifier_path)
        self.regressor = joblib.load(regressor_path)

        self.classifier_input_names = list(self.classifier.feature_names_in_)
        self.regressor_input_names = list(self.regressor.feature_names_in_)

    def predict(self, hall_values):
        """
        hall_values: 길이 12의 list

        return:
            model1_output: classifier의 6개 확률값
            model2_output: regressor의 최종 예측값 1개
        """

        hall_values = np.array(hall_values, dtype=float).reshape(-1)

        if len(hall_values) != 12:
            raise ValueError(f"hall_values는 12개여야 합니다. 현재 입력 개수: {len(hall_values)}")

        # model1 input: 12개
        x1 = pd.DataFrame(
            [hall_values],
            columns=self.classifier_input_names
        )

        # model1 output: 6개 확률값
        model1_output = self.classifier.predict_proba(x1).reshape(-1)
        model1_class = self.classifier.predict(x1).reshape(-1)[0]
        if len(model1_output) != 6:
            raise ValueError(f"model1 출력은 6개여야 합니다. 현재 출력 개수: {len(model1_output)}")

        # model2 input: hall_values 12개 + model1_output 6개 = 18개
        x2_values = np.concatenate([hall_values, model1_output])

        x2 = pd.DataFrame(
            [x2_values],
            columns=self.regressor_input_names
        )

        # model2 output: 최종 예측값 1개
        model2_output = self.regressor.predict(x2).reshape(-1)[0]

        return model1_class,model1_output.tolist(), float(model2_output)


if __name__ == "__main__":
    hall_values = [
        12.1, 3.4, -5.2,
        8.0, 1.1, 2.2,
        4.4, 5.5, 6.6,
        7.7, 8.8, 9.9
    ]

    ai = AIInference(
        classifier_path="./model/mlp_classifier_v5.joblib",
        regressor_path="./model/mlp_regressor_v5.joblib"
    )

    model1_output, model2_output = ai.predict(hall_values)

    print("model1_output:", model1_output)
    print("model2_output:", model2_output)