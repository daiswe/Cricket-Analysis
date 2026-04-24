import time
import os

while True:
    os.system("echo alive > /tmp/keep_alive.txt")
    print("Keeping instance alive...", flush=True)
    time.sleep(60)

# pm2 start --name heartbeat 'python3 heartbeat_process.py'