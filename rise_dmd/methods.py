from rise_dmd.dmd_warmup import DMDWarmupTrainer
from rise_dmd.rise_trainer import RISEDMDTrainer

METHOD_CLASSES = {"dmd": DMDWarmupTrainer, "rise_dmd": RISEDMDTrainer}

def create_method(config, accelerator, run_dir):
    return METHOD_CLASSES[config.method](config, accelerator, run_dir)
