# Python kernel run in a separate interpreter by the python tool.
#
# This file is sent to the interpreter with ``-c`` and must stay stdlib-only and
# compatible with old Pythons (3.8+). Protocol: one JSON request per line on the
# original stdin, one JSON reply per line on the original stdout. User code gets
# an empty stdin, and its stdout/stderr (including C-level and subprocess
# output) is captured per cell at the file-descriptor level.
import ast
import io
import json
import linecache
import os
import sys
import tempfile
import traceback

MAX_VALUE = 10000


def main():
    proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    sys.stdin = io.StringIO("")
    namespace = {"__name__": "__main__", "__builtins__": __builtins__}
    cell = 0
    proto_out.write(json.dumps({"ready": sys.version.split()[0]}) + "\n")
    for line in proto_in:
        request = json.loads(line)
        op = request.get("op")
        if op == "exec":
            cell += 1
            reply = run_cell(request.get("code", ""), namespace, cell)
        elif op == "names":
            names = sorted(k for k in namespace if not k.startswith("_"))
            reply = {"names": names}
        else:
            reply = {"error": "unknown op %r" % (op,)}
        proto_out.write(json.dumps(reply) + "\n")


def run_cell(code, namespace, cell):
    filename = "<cell %d>" % cell
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    capture = tempfile.TemporaryFile()
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    os.dup2(capture.fileno(), 1)
    os.dup2(capture.fileno(), 2)
    value = None
    error = None
    try:
        tree = ast.parse(code, filename, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, filename, "exec"), namespace)
        if last is not None:
            result = eval(compile(last, filename, "eval"), namespace)
            if result is not None:
                namespace["_"] = result
                value = repr(result)
                if len(value) > MAX_VALUE:
                    value = value[:MAX_VALUE] + "... [repr clipped]"
    except KeyboardInterrupt:
        error = "KeyboardInterrupt: the cell was interrupted (timeout)"
    except SyntaxError as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc))
    except BaseException as exc:  # includes SystemExit: the kernel keeps running
        tb = exc.__traceback__.tb_next if exc.__traceback__ is not None else None
        error = "".join(traceback.format_exception(type(exc), exc, tb))
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
    capture.seek(0)
    output = capture.read().decode("utf-8", "replace")
    capture.close()
    return {"output": output, "value": value, "error": error}


main()
