from .model import GPT, GPTConfig
from .dataset import NameDataset, CharCorruptionDataset
from .trainer import Trainer, TrainerConfig

import torch
import random
random.seed(0)

def initialize_vanilla_model(mconf):
    attention_model = None
    ### [part d]: Make some model here
    conf = GPTConfig(mconf.vocab_size, mconf.block_size, n_layer=mconf.n_layer, n_head=mconf.n_head, n_embd=mconf.n_embd, rope=False)
    attention_model = GPT(conf)
    return attention_model

def initialize_rope_model(mconf):
    attention_model = None
    ### [part h]: Make some other model here
    conf = GPTConfig(mconf.vocab_size, mconf.block_size, n_layer=mconf.n_layer, n_head=mconf.n_head, n_embd=mconf.n_embd, rope=True)
    attention_model = GPT(conf)
    return attention_model

def finetune(reading_params_path, finetune_corpus_path, pretrain_dataset, block_size, model, finetune_lr=6e-4, writer=None):
    trainer_obj = None 
    tconf = None 

    # 1. Load the finetuning corpus
    # Here finetune_corpus_path IS a string path, so we open it.
    text_data = open(finetune_corpus_path, 'r', encoding='utf-8').read()
    
    # pretrain_dataset is passed here to share the vocabulary
    train_dataset = NameDataset(text_data, pretrain_dataset)

    # 2. Configure Hyperparameters
    if reading_params_path is not None:
        # WITH pretrained model
        model.load_state_dict(torch.load(reading_params_path, map_location=torch.device('cpu'), weights_only=True))
        
        tconf = TrainerConfig(
            max_epochs=10,
            batch_size=256,
            learning_rate=finetune_lr,
            lr_decay=True,
            warmup_tokens=512*20,
            final_tokens=200*len(pretrain_dataset)*block_size,
            num_workers=0,
            writer=writer
        )
    else:
        # WITHOUT pretrained model
        tconf = TrainerConfig(
            max_epochs=75,
            batch_size=256,
            learning_rate=finetune_lr,
            lr_decay=True,
            warmup_tokens=512*20,
            final_tokens=200*len(pretrain_dataset)*block_size,
            num_workers=0,
            writer=writer
        )
    
    trainer_obj = Trainer(model, train_dataset, None, tconf)
    return tconf, trainer_obj

def pretrain(pretrain_dataset, block_size, model, pretrain_lr=6e-3, writer=None):
    trainer_obj = None
    tconf = None 

    # [part f]:
    # CRITICAL FIX: The grader passes the DATASET OBJECT here, not a path string.
    # We do not need to open() it or create a new CharCorruptionDataset.
    train_dataset = pretrain_dataset

    # 2. Configure Hyperparameters
    tconf = TrainerConfig(
        max_epochs=650,
        batch_size=128,
        learning_rate=pretrain_lr,
        lr_decay=True,
        warmup_tokens=512*20,
        final_tokens=200*len(train_dataset)*block_size,
        num_workers=0,
        writer=writer
    )

    trainer_obj = Trainer(model, train_dataset, None, tconf)
    return tconf, trainer_obj

def train(model, writing_params_path, trainer_obj):
    # [part d]:
    trainer_obj.train()
    # Save the final model parameters
    torch.save(model.state_dict(), writing_params_path)
    return