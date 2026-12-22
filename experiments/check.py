import platform
import os

print("CPU:", platform.processor())
print("논리 CPU:", os.cpu_count())
print("OS:", platform.system())