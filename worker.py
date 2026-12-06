import time
from datetime import datetime
from logger import init_db
from retrain_flywheel import retrain_from_failures

POLL_INTERVAL_SEC = 60  # Checks every 60s for new logged routing failures/escalations

def run_worker():
    init_db()
    print(f"[{datetime.now().isoformat()}] Background Verification & Flywheel Worker started.")
    while True:
        try:
            retrain_from_failures()
        except Exception as e:
            print(f"[{datetime.now().isoformat()}] Worker cycle error: {e}")
        time.sleep(POLL_INTERVAL_SEC)

if __name__ == "__main__":
    run_worker()