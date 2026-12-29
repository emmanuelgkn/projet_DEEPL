import os
import numpy as np
import math 
import argparse
import torch
from GPTnano import CausalSelfAttentionRoPE



def parse_args():
    p = argparse.ArgumentParser(description="Train and Compare different configuration of nanoGPT")
    
    p.add_argument("--vocab_size", type=int, default=1024, help="BPE target vocab size")
    p.add_argument("--max_len", type=int, default=256, help="context length (tokens)")
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--bias", action="store_true", help="use bias in Linear layers")

    