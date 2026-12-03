import sys, traceback
try:
    from crypto_agent.orchestrator import *
    with open("test_result.txt", "w", encoding="utf-8") as f:
        f.write("Import OK\n")
except Exception as e:
    with open("test_result.txt", "w", encoding="utf-8") as f:
        traceback.print_exc(file=f)
