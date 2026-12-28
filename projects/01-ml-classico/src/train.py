import hashlib
import json
from pathlib import Path

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def main():
    out_dir = Path("projects/01-ml-classico/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dataset sintético tabular para validar o fluxo ponta a ponta
    X, y = make_classification(
        n_samples=1000, n_features=10, n_informative=6, weights=[0.8, 0.2], random_state=42
    )
    X = X.astype("float32")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)

    # Exportação segura em ONNX (sem pickle)
    initial_type = [("float_input", FloatTensorType([None, X.shape[1]]))]
    onx = convert_sklearn(clf, initial_types=initial_type)
    model_path = out_dir / "classifier.onnx"
    model_bytes = onx.SerializeToString()
    model_path.write_bytes(model_bytes)

    model_sha256 = hashlib.sha256(model_bytes).hexdigest()

    # Salva predições para avaliação desacoplada
    y_prob = clf.predict_proba(X_test)[:, 1].tolist()
    preds_path = out_dir / "predictions.json"
    preds_path.write_text(
        json.dumps({"y_true": y_test.tolist(), "y_prob": y_prob}),
        encoding="utf-8",
    )

    print(f"[01-ml-classico] Modelo ONNX salvo em: {model_path}")
    print(f"[01-ml-classico] SHA-256: {model_sha256}")
    print(f"[01-ml-classico] Predições salvas em: {preds_path}")


if __name__ == "__main__":
    main()