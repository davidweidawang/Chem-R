#!/bin/bash

set -x

export PYTHONUNBUFFERED=1
export WANDB_MODE=offline

MODEL_PATH="/model/Chem-R-SFT"

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    worker.actor.model.model_path=${MODEL_PATH}
