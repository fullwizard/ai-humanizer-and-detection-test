import time
from pathlib import Path

log = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.claude/"
           "worktrees/agent-a5d4867cb818f8d5a/logs/pools_round.log")
while "ALL DONE" not in log.read_text() if log.exists() else False:
    time.sleep(300)
print("ROUND COMPLETE")
for line in log.read_text().splitlines():
    if "rc=" in line or "ALL DONE" in line:
        print(line)
