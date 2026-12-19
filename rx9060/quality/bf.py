import sys, json, re, resource

sys.path.insert(0, "/bench")
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
r = json.loads(input())
allowed = {x["function"]["name"] for x in r["tools"]}
turns = [[] for _ in r["question"]]
for line in sys.stdin:
    step = json.loads(line)
    if step == "check":
        result = multi_turn_checker(turns, r["truth"], r, "multi_turn_base", "bench")
        print(json.dumps([result["valid"], result.get("error_type", "")]), flush=True)
        break
    i, calls = step
    strings = []
    for c in calls:
        name = c["name"]
        try:
            args = json.loads(c["arguments"]) if isinstance(c["arguments"], str) else c["arguments"]
            if (
                name not in allowed
                or not isinstance(args, dict)
                or not all(re.fullmatch("[a-zA-Z_]\\w*", k) for k in args)
            ):
                raise ValueError()
            strings.append(name + "(" + ",".join(k + "=" + repr(v) for k, v in args.items()) + ")")
        except (ValueError, TypeError):
            print("null", flush=True)
            break
    if len(strings) != len(calls):
        continue
    calls = strings
    turns[i].append(calls)
    results, _ = execute_multi_turn_func_call(
        calls, r["initial_config"], r["involved_classes"], "bench", r["id"]
    )
    print(json.dumps(results), flush=True)
