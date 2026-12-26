"""Train one model with early stopping on the validation split (protocols P1 and P2).

After every epoch the model is scored on the validation set with the strategy of the
configuration (sampled negatives for P1, full catalogue for P2). The checkpoint with the
best validation score is kept. Test interactions are never used.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from train_baseline_budget import atomic_json, make_loader, mapping_digest
from warprec.common import initialize_datasets, standard_optimizer
from warprec.data.reader import ReaderFactory
from warprec.evaluation.evaluator import Evaluator
from warprec.recommenders.trainer.trainer import EarlyStopping
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_train_configuration
from warprec.utils.helpers import retrieve_evaluation_dataloader
from warprec.utils.registry import model_registry

NOT_PARAMETERS = ("meta", "optimization", "early_stopping", "lr_scheduler")


def validation_score(model, dataset, evaluation, device):
    name, k = evaluation.validation_metric.split("@")
    evaluator = Evaluator([name], [int(k)], train_set=dataset.train_set.get_sparse(),
                          beta=evaluation.beta, pop_ratio=evaluation.pop_ratio,
                          feature_lookup=dataset.get_features_lookup(),
                          user_cluster=dataset.get_user_cluster(), item_cluster=dataset.get_item_cluster())
    loader = retrieve_evaluation_dataloader(dataset=dataset, model=model, strategy=evaluation.strategy,
                                            num_negatives=evaluation.num_negatives, seed=evaluation.seed)
    model.eval()
    evaluator.evaluate(model=model, dataloader=loader, strategy=evaluation.strategy, dataset=dataset,
                       device=device, verbose=False)
    return float(next(iter(evaluator.compute_results()[int(k)].values())))


def train(config, name, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "SUCCESS").exists():
        print(f"{name} already trained in {out}")
        return
    dataset, validation, _ = initialize_datasets(
        reader=ReaderFactory.get_reader(config=config), callback=WarpRecCallback(), config=config)
    if validation is None:
        raise ValueError("The configuration has no validation split")
    digest = mapping_digest(dataset)
    if mapping_digest(validation) != digest:
        raise ValueError("Training and validation mappings differ")

    model_config = dict(config.models[name])
    params = {k: (v[-1] if isinstance(v, list) else v) for k, v in model_config.items() if k not in NOT_PARAMETERS}
    params["corrected_training"] = True
    stopping = dict(model_config["early_stopping"])
    stopper = EarlyStopping("score", "max", stopping["patience"], stopping["grace_period"])

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = config.general.device
    model = model_registry.get_class(name)(
        params=params, interactions=dataset.train_set, info=dataset.info(), seed=42).to(device)
    optimizer = standard_optimizer(model)
    generator = torch.Generator().manual_seed(42)
    loader = make_loader(model, dataset, params, 0, generator)
    history, best = [], -float("inf")
    for epoch in range(1, int(params["epochs"]) + 1):
        if epoch > 1 and name == "BERT4Rec":
            loader = make_loader(model, dataset, params, epoch - 1, generator)
        model.train()
        start, total, count = time.monotonic(), 0.0, 0
        for batch in loader:
            batch = [x.to(device) for x in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = model.train_step(batch, epoch - 1)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch[0])
            count += len(batch[0])
        seconds = time.monotonic() - start
        score = validation_score(model, validation, config.evaluation, device)
        history.append(dict(epoch=epoch, loss=total / count, validation=score, seconds=seconds))
        if score > best:
            best = score
            tmp = out / "checkpoint.tmp"
            torch.save(dict(model_state=model.state_dict(), params=params, info=dataset.info(), model_name=name,
                            mapping_digest=digest, epoch=epoch, validation=score), tmp)
            tmp.replace(out / "checkpoint.pt")
        atomic_json(out / "training_log.json", history)
        print(f"{name} epoch={epoch} loss={total / count:.6f} {config.evaluation.validation_metric}={score:.6f} "
              f"sec={seconds:.1f}", flush=True)
        if stopper(name, dict(score=score, training_iteration=epoch)):
            break
    summary = dict(model=name, epochs_run=len(history), best_epoch=max(history, key=lambda h: h["validation"])["epoch"],
                   best_validation=best, validation_metric=config.evaluation.validation_metric)
    (out / "SUCCESS").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    train(load_train_configuration(args.config), args.model, Path(args.output_dir))


if __name__ == "__main__":
    main()
