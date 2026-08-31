import joblib
import numpy as np
import pandas as pd
from pathlib import Path


class AIInference:
    def __init__(
        self,
        classifier_path="./models/mlp_classifier_zscore.joblib",
        regressor_path="./models/mlp_regressor_zscore.joblib",
    ):
        module_dir = Path(__file__).resolve().parent

        def resolve_model_path(path):
            path = Path(path)
            return path if path.is_absolute() else module_dir / path

        self.classifier = joblib.load(resolve_model_path(classifier_path))
        self.regressor = joblib.load(resolve_model_path(regressor_path))

        self.classifier_input_names = list(self.classifier.feature_names_in_)
        self.regressor_input_names = list(self.regressor.feature_names_in_)

        if len(self.classifier_input_names) != 12:
            raise ValueError(
                f"classifier 입력 feature는 12개여야 합니다. 현재: {len(self.classifier_input_names)}"
            )

    def predict(self, hall_zscore_values):
        """
        hall_zscore_values: 길이 12의 list 또는 numpy array
            - 반드시 z-score 변환이 끝난 Hall 12채널 값이어야 함.
            - z = (raw - baseline_mean) / baseline_std

        return:
            model1_class: classifier가 예측한 클래스 1개
            model1_output: classifier의 클래스별 확률값 list
            model2_output: regressor의 최종 예측값 1개
        """

        hall_zscore_values = np.array(hall_zscore_values, dtype=float).reshape(-1)

        if len(hall_zscore_values) != 12:
            raise ValueError(
                f"hall_zscore_values는 12개여야 합니다. 현재 입력 개수: {len(hall_zscore_values)}"
            )

        # model1 input: z-score Hall 12채널
        x1 = pd.DataFrame(
            [hall_zscore_values],
            columns=self.classifier_input_names,
        )

        # model1 output: 클래스별 확률값
        model1_output = self.classifier.predict_proba(x1).reshape(-1)
        model1_class = self.classifier.predict(x1).reshape(-1)[0]

        # model2 input: z-score Hall 12채널 + classifier 확률값
        x2_values = np.concatenate([hall_zscore_values, model1_output])

        if len(x2_values) != len(self.regressor_input_names):
            raise ValueError(
                "regressor 입력 feature 개수가 맞지 않습니다. "
                f"현재 입력값 개수: {len(x2_values)}, "
                f"regressor feature 개수: {len(self.regressor_input_names)}\n"
                "학습 당시 regressor 입력이 [Hall 12채널 + classifier 확률값] 구조였는지 확인하세요."
            )

        x2 = pd.DataFrame(
            [x2_values],
            columns=self.regressor_input_names,
        )

        model2_output = self.regressor.predict(x2).reshape(-1)[0]

        return model1_class, model1_output.tolist(), float(model2_output)


if __name__ == "__main__":
    # 테스트용 임의 z-score 값 12개
    hall_zscore_values = [
        0.1, 0.2, -0.3,
        0.4, -0.5, 0.6,
        -0.7, 0.8, -0.9,
        1.0, -1.1, 1.2,
    ]

    ai = AIInference(
        classifier_path="./models/mlp_classifier_zscore.joblib",
        regressor_path="./models/mlp_regressor_zscore.joblib",
    )

    model1_class, model1_output, model2_output = ai.predict(hall_zscore_values)

    print("model1_class:", model1_class)
    print("model1_output:", model1_output)
    print("model2_output:", model2_output)
