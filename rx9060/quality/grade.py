import json, sys, resource

resource.setrlimit(resource.RLIMIT_AS, (2200 * 1024**2,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (90,) * 2)
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
sys.path.insert(0, "/")
import testing_util

tests, code = json.load(sys.stdin)
print("READY", flush=True)
result, meta = testing_util.run_test({"input_output": json.dumps(tests)}, test=code)
print("PASS" if len(result) == len(tests["inputs"]) and all(v is True for v in result) else "FAIL", flush=True)
