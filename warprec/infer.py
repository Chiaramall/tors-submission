import argparse
from argparse import Namespace
import os
from os.path import join, dirname
import json

import torch
import warprec
from warprec.data.dataset import Dataset
from warprec.data.reader import ReaderFactory
from warprec.data.splitting import Splitter
from warprec.utils.config import load_train_configuration
from warprec.utils.logger import logger
from warprec.utils.helpers import retrieve_evaluation_dataloader
from warprec.evaluation.evaluator import Evaluator
from warprec.utils.registry import model_registry


def main(args: Namespace):
    """Main function to start the experiment.

    This method will start the inference pipeline.
    """
    logger.msg("Starting inference.")

    # Config parser testing
    config = load_train_configuration(args.config)

    # Reader module testing
    reader = ReaderFactory.get_reader(config=config)

    # Dataset loading
    dataset = None
    if config.reader.loading_strategy == "dataset":
        data = reader.read_tabular(
            **config.reader.model_dump(exclude=["labels", "dtypes"]),
            column_names=config.reader.column_names(),
            dtypes=config.reader.column_dtype(),
        )

        # Splitter testing
        if config.splitter:
            splitter = Splitter()

            if config.reader.data_type == "transaction":
                # Gather splitting configurations
                test_configuration = config.splitter.test_splitting.model_dump()
                val_configuration = config.splitter.validation_splitting.model_dump()

                # Add tag to distinguish test and validation keys
                test_configuration = {
                    f"test_{key}": value for key, value in test_configuration.items()
                }
                val_configuration = {
                    f"val_{key}": value for key, value in val_configuration.items()
                }

                # Compute splitting
                train, val, test = splitter.split_transaction(
                    data,
                    **config.reader.labels.model_dump(
                        exclude=["cluster_label", "context_labels"]
                    ),
                    **test_configuration,
                    **val_configuration,
                )
                dataset = Dataset(
                    train,
                    test,
                    batch_size=config.evaluation.batch_size,
                    rating_type=config.reader.rating_type,
                    user_id_label=config.reader.labels.user_id_label,
                    item_id_label=config.reader.labels.item_id_label,
                    rating_label=config.reader.labels.rating_label,
                    timestamp_label=config.reader.labels.timestamp_label,
                    cluster_label=config.reader.labels.cluster_label,
                    context_labels=config.reader.labels.context_labels,
                    precision=config.general.precision,
                )
            else:
                raise ValueError("Data type not yet supported.")
        else:
            # This branch is for 100% train and 0% test
            pass

    elif config.reader.loading_strategy == "split":
        if config.reader.data_type == "transaction":
            train, val, test = reader.read_tabular_split(
                **config.reader.split.model_dump(),
                column_names=config.reader.column_names(),
                dtypes=config.reader.column_dtype(),
            )
            dataset = Dataset(
                train,
                test,
                batch_size=config.evaluation.batch_size,
                rating_type=config.reader.rating_type,
                user_id_label=config.reader.labels.user_id_label,
                item_id_label=config.reader.labels.item_id_label,
                rating_label=config.reader.labels.rating_label,
                timestamp_label=config.reader.labels.timestamp_label,
                cluster_label=config.reader.labels.cluster_label,
                context_labels=config.reader.labels.context_labels,
                precision=config.general.precision,
            )
        else:
            raise ValueError("Data type not yet supported.")

    # Models to infer
    models = list(config.models.keys())

    evaluator = Evaluator(
        list(config.evaluation.metrics),
        list(config.evaluation.top_k),
        train_set=dataset.train_set.get_sparse(),
        beta=config.evaluation.beta,
        pop_ratio=config.evaluation.pop_ratio,
    )

    for model_name in models:
        # Restoring model to previous state
        params_config = config.models[model_name]
        checkpoint_path = params_config["meta"]["load_from"]
        logger.msg(f"Loading checkpoint for {model_name} from {checkpoint_path}")
        
        try:
            # Load actual hyperparameters from params.json in the trial directory
            trial_dir = dirname(dirname(checkpoint_path))  # Go up from checkpoint_000049 to trial dir
            params_file = join(trial_dir, "params.json")
            
            if not os.path.exists(params_file):
                logger.msg(f"✗ params.json not found at {params_file}")
                continue
            
            with open(params_file, 'r') as f:
                model_params = json.load(f)
            
            # Load checkpoint with weights_only=False to handle any serialized objects
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            
            # Extract model_state if checkpoint is wrapped
            if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
                state_dict = checkpoint['model_state']
            else:
                state_dict = checkpoint
            
            # Create model instance with actual hyperparameters
            model = model_registry.get_class(model_name)(
                params=model_params,
                interactions=dataset.train_set,
                info={
                    "n_users": dataset.train_set._og_nuid,
                    "n_items": dataset.train_set._og_niid
                }
            )
            
            # Load state dict with strict=False to handle mismatches
            model.load_state_dict(state_dict, strict=False)
            
            # Move model to device and set to eval mode
            model = model.to('cpu')
            model.eval()
            logger.msg(f"✓ Successfully loaded {model_name}")
            
        except Exception as e:
            logger.msg(f"✗ Failed to load {model_name}: {str(e)[:100]}")
            continue

        # Get evaluation dataloader using the helper
        eval_dataloader = retrieve_evaluation_dataloader(
            dataset=dataset,
            model=model,
            strategy="full"  # Use full evaluation strategy
        )
        
        evaluator.evaluate(
            model=model,
            dataloader=eval_dataloader,
            strategy="full",
            dataset=dataset,
            device="cpu",
            verbose=True
        )
        results = evaluator.compute_results()
        evaluator.print_console(results, f"Results - {model_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        action="store",
        required=True,
        help="Config file local path",
    )
    args = parser.parse_args()
    main(args)
