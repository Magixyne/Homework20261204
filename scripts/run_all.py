"""一键复跑：打标 → 数据准备 → 实验 → 交叉验证 → 补充分析 → 手算 → 出图。"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_GROUPS = {
    "data/labeled": "api_labels.csv labeled_reviews.csv",
    "data/processed": "modeling_dataset.csv calibration_template.csv",
    "outputs/metrics": (
        "label_stats.json model_comparison.csv test_predictions.csv feature_importance.csv experiment_meta.json "
        "cv_comparison.csv cv_summary.json cv_lift.json extra_analysis.json hand_calc.json"
    ),
    "outputs/models": "lightgbm.txt scores.npz cv_oof.npz",
    "outputs/figures": (
        "00_label_overview.png 01_model_comparison.png 02_pr_roc.png 03_decision_boundary.png 04_shap_summary.png "
        "05_shap_dependence.png 06_feature_distribution.png 07_confusion_matrix.png 08_ops_tradeoff.png "
        "09_feature_importance.png"
    ),
}
ARTIFACTS = tuple(f"{folder}/{name}" for folder, files in ARTIFACT_GROUPS.items() for name in files.split())
CHECKPOINT = "data/labeled/deepseek_raw.jsonl"


def fingerprints(root: Path, paths) -> dict:
    hashes = {}
    for path in paths:
        try:
            with (root / path).open("rb") as file:
                hashes[str(path)] = hashlib.file_digest(file, "sha256").hexdigest()
        except FileNotFoundError:
            hashes[str(path)] = None
    return hashes


def source_state(root: Path) -> dict:
    from importlib.metadata import version

    files = ["requirements.txt", "scripts/run_all.py", "data/raw_reviews.csv"]
    for pattern in ("src/*.py", "data/label_parts/label_*_labeled.csv"):
        files.extend(path.relative_to(root).as_posix() for path in root.glob(pattern))
    requirements = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [requirement.partition("==")[0] for requirement in requirements if "==" in requirement]
    return {"source": fingerprints(root, files), "python": sys.version,
            "packages": {name: version(name) for name in packages}}


def reusable(root: Path, manifest: Path) -> bool:
    try:
        committed = manifest.read_bytes()
        previous = json.loads(committed)
        products = fingerprints(root, (CHECKPOINT, *ARTIFACTS))
        return (None not in products.values()
                and previous == (source_state(root) | {"artifacts": products})
                and committed == manifest.read_bytes())
    except (FileNotFoundError, ValueError):
        return False


def ensure_artifacts(root: Path, rebuild, *, force=False) -> bool:
    manifest = root / "outputs/.run_all.json"
    if not force and reusable(root, manifest):
        return False

    from filelock import FileLock

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(manifest) + ".lock"):
        if not force and reusable(root, manifest):
            return False
        sources = source_state(root)
        manifest.unlink(missing_ok=True)
        rebuild()
        products = fingerprints(root, (CHECKPOINT, *ARTIFACTS))
        if sources != source_state(root) or None in products.values():
            raise RuntimeError("Inputs changed during the run or a required artifact is missing")
        from src.config import replace_bytes

        replace_bytes(manifest, json.dumps(sources | {"artifacts": products}).encode())
        return True


def rebuild_pipeline() -> None:
    from src import analysis, cv_eval, experiment, hand_calc, label, prepare, visualize

    def stage(name, action, *args, **kwargs):
        print(f"\n=== {name} ===", flush=True)
        return action(*args, **kwargs)

    stage("异步 LLM 打标", label.main, [], prepare=False)
    stage("数据准备与校准模板", prepare.build)
    df = experiment.load_dataset()
    evaluation = stage("测试集实验", experiment.main, df)
    stage("5 折交叉验证", cv_eval.main, df)
    stage("补充分析", analysis.main, df, evaluation)
    stage("手算验算", hand_calc.main)
    stage("中文图表", visualize.main)


def main() -> None:
    force = False
    if len(sys.argv) > 1:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--force", action="store_true", help="重建全部产物，仍复用已有标签")
        force = parser.parse_args().force
    sys.path.insert(0, str(ROOT))
    rebuilt = ensure_artifacts(ROOT, rebuild_pipeline, force=force)
    print("\n全部完成。产物见 outputs/ 与 report/" if rebuilt else "输入与产物的校验值一致，复用上次完成的运行。")


if __name__ == "__main__":
    main()
