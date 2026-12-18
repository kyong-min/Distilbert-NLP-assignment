DATA_PATH = "data/IMDB Dataset.csv"
BEST_MODEL_PATH = "best_model"

TRAIN_SIZE = 25000       # IMDB 공식 train split 전체
VAL_RATIO = 0.1
TEST_SIZE = 5000         # 나머지 25k에서 5k 테스트

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 2
