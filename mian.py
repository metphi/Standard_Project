# main.py
from data.registry   import DATASET_REGISTRY, LOADER_REGISTRY
from trainer.registry import TRAINER_REGISTRY
from models.registry  import MODEL_REGISTRY
from omegaconf import OmegaConf

# 自动import所有实现类，触发装饰器注册
import data.datasets 
import trainer.trainers 
import data.loaders
import models.models

def main(config):
    train_dataset = DATASET_REGISTRY.build(config.data.type, config, split='train')
    val_dataset   = DATASET_REGISTRY.build(config.data.type, config, split='val')

    train_loaders = LOADER_REGISTRY.build(
        config.loader.type,
        dataset=train_dataset,
        config=config
    )
    val_loader = LOADER_REGISTRY.build(
        config.loader.type,
        dataset=val_dataset,
        config=config
    )
    loaders = {"train": train_loaders, "val": val_loader}

    model   = MODEL_REGISTRY.build(config.model.type, config)
    trainer = TRAINER_REGISTRY.build(config.trainer.type, model, loaders, config)
    trainer.train()