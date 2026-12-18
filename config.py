DATA_PATH = "data/IMDB Dataset.csv"
BEST_MODEL_PATH = "best_model"

TRAIN_SIZE = 20000
VAL_RATIO = 0.1          # train에서 10% → val set으로 분리
TEST_SIZE = 1000

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 2  # val accuracy가 N 에폭 연속 개선 없으면 중단
