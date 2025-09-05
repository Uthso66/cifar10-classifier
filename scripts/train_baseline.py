import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from src.train import train
from src.utils import set_seed

set_seed(0)

if __name__ == "__main__":
    train()