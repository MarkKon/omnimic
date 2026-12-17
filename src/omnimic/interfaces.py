"""Command line and local HTTP access to the plugin's MCP tools. One table of tools, so all three take the same names and arguments."""

import argparse
import asyncio
import contextlib
import difflib
import json
import logging
import os
import socket
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

LIMIT = 64 * 1024
PORT = 8000


async def call(tool, args):
    """Runs a tool. Returns (its JSON, 200) or ({"error": ...}, HTTP status)."""
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

    from plugin.server.server import mcp

    if not isinstance(args, dict):
        return {"error": "Expected a JSON object of tool arguments"}, 400
    try:
        result = await mcp.call_tool(tool.name, args)
    except UnexpectedToolError as exc:
        logging.getLogger("omnimic").error("%s failed", tool.name, exc_info=exc)
        return {"error": f"{tool.name} failed inside OmniMic. The details are in the log."}, 500
    except ToolError as exc:
        return {"error": str(exc)}, 422
    # The plugin returns a JSON text block followed by an optional image preview.
    return json.loads(result.content[0].text), 200


# ---------------------------------------------------------------- HTTP


def api(tools):
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    class LocalOnly:
        """No web page may use the server: not from another site, and not under another host name."""

        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                headers = dict(scope["headers"])
                host = headers.get(b"host", b"").decode("latin-1").rsplit(":", 1)[0]
                if host not in ("localhost", "127.0.0.1") or b"origin" in headers:
                    return await JSONResponse({"error": "Local non-browser clients only"}, 403)(scope, receive, send)
            await self.app(scope, receive, send)

    async def index(request):
        return JSONResponse({"usage": "POST /<tool> with a JSON object of arguments", "tools": {
            name: {"description": t.description, "arguments": t.input_schema["properties"], "required": t.input_schema.get("required", [])}
            for name, t in tools.items()}})

    async def post(request):
        name = request.path_params["name"]
        if name not in tools:
            return JSONResponse({"error": f"Unknown tool {name}.{suggest(name, tools)} GET / lists the tools."}, 404)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > LIMIT:
                return JSONResponse({"error": "Request exceeds 64 KiB"}, 413)
            body.extend(chunk)
        try:
            args = json.loads(body) if body else {}
        except (ValueError, RecursionError):
            return JSONResponse({"error": "Invalid JSON"}, 400)
        data, status = await call(tools[name], args)
        return JSONResponse(data, status)

    async def error(request, exc):
        return JSONResponse({"error": exc.detail}, exc.status_code, headers=exc.headers)

    return Starlette(
        routes=[Route("/", index, methods=["GET"]), Route("/{name}", post, methods=["POST"])],
        middleware=[Middleware(LocalOnly)],
        exception_handlers={404: error, 405: error},
    )


def serve(tools, port):
    import uvicorn

    from plugin.server.server import warm_up

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
    except (OSError, OverflowError) as exc:
        raise SystemExit(f"omnimic serve: cannot use port {port} ({getattr(exc, 'strerror', None) or exc}). Choose another with --port.") from exc
    threading.Thread(target=warm_up, daemon=True).start()  # the first request then finds the model loaded
    print(f"OmniMic on http://localhost:{port}. GET / lists the tools, Ctrl+C stops.", file=sys.stderr)
    with contextlib.suppress(KeyboardInterrupt):  # Ctrl+C is the normal way to stop
        uvicorn.Server(uvicorn.Config(api(tools), log_level="warning")).run(sockets=[listener])


def ask_server(tool, args, port):
    """Runs a tool in `omnimic serve`: the simulated microscope lives there between commands."""
    if "output_dir" in tool.input_schema["properties"]:  # the folder of this shell, not of the server
        args["output_dir"] = str(Path(args.get("output_dir") or os.environ.get("OMNIMIC_OUTPUT") or "omnimic_results").expanduser().absolute())
    request = urllib.request.Request(f"http://127.0.0.1:{port}/{tool.name}", json.dumps(args).encode())
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(request) as response:
            return json.load(response), 200
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read()
    except urllib.error.URLError:
        return {"error": f"The simulated microscope runs in the OmniMic server, and none answers on port {port}. Start `omnimic serve` in another terminal."}, 503
    try:
        return {"error": json.loads(text)["error"]}, status
    except (ValueError, KeyError, TypeError):
        return {"error": f"Port {port} is used by another program. Choose another --port for both commands."}, 502


# ---------------------------------------------------------------- command line


def suggest(name, known):
    near = difflib.get_close_matches(name, known, 1)
    return f" Did you mean {near[0]}?" if near else ""


def readable(value, indent=0):
    """The JSON of a tool as indented lines for people; short lists and objects stay on one line."""
    pad, lines = "  " * indent, []

    def flat(v):
        return not isinstance(v, (dict, list))

    def said(v):
        return {None: "-", True: "yes", False: "no"}[v] if v is None or isinstance(v, bool) else str(v)

    for key, v in value.items():
        name = pad + key.replace("_", " ")
        if isinstance(v, dict) and v:
            lines += [name, *readable(v, indent + 1)]
        elif isinstance(v, list) and any(not flat(x) for x in v):
            lines += [name, *(pad + "  " + ("  ".join(f"{k} {said(y)}" for k, y in x.items()) if isinstance(x, dict) else str(x)) for x in v)]
        else:
            lines.append(f"{name}: " + (said(v) if flat(v) else ", ".join(map(said, v)) or "none"))
    return lines


def parser(tools):
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(2, f"{self.prog}: {message}\nSee {self.prog} --help\n")

    root = Parser(prog="omnimic", description="One small microscopy model on this computer: defects, lattice, outlines, noise, blur, and a simulated microscope.",
                  epilog="Example: omnimic describe_image demo/images/crystal_blurred_noisy.png. Options of one command: omnimic find_defects --help")
    commands = root.add_subparsers(dest="command", required=True, metavar="command", title="commands")
    commands.add_parser("download", help="Download and verify the model and TEM-view simulator")
    server = commands.add_parser("serve", help="Start the HTTP server on this computer", description="Serve every tool at http://localhost:8000/<tool>. Also needed for the microscope_* commands.")
    server.add_argument("--port", type=int, default=PORT, help="Default: %(default)s")
    for name, tool in tools.items():
        about = " ".join(tool.description.split())
        cmd = commands.add_parser(name, help=about.split(". ")[0].split(": ")[0].rstrip("."), description=about)
        cmd.add_argument("--json", action="store_true", dest="as_json", help="Print JSON. This is the default when the output is not a terminal")
        if name.startswith("microscope_"):
            cmd.add_argument("--port", type=int, default=PORT, help="Port of the running `omnimic serve`. Default: %(default)s")
        required = tool.input_schema.get("required", [])
        for key, field in tool.input_schema["properties"].items():
            spec = field.get("anyOf", [field])[0]
            options = {"help": field.get("description", "").replace("%", "%%")}
            # files are given by position, as in `omnimic describe_image demo/images/crystal_blurred_noisy.png`
            if key in required and (key == required[0] or key.startswith("ronchigram")):
                cmd.add_argument(key, **options)
                continue
            kind = spec.get("type")
            if kind == "boolean":
                options["action"] = argparse.BooleanOptionalAction
            else:
                options["type"] = {"number": float, "integer": int, "object": json_object}.get(kind, str)
                options["choices"] = spec.get("enum")
                if not options["choices"]:
                    options["metavar"] = {"number": "NUMBER", "integer": "N", "object": "JSON"}.get(kind, "DIR" if key.endswith("_dir") else "FILE" if "Path" in options["help"] or "Image" in options["help"] else "TEXT")
            cmd.add_argument("--" + key.replace("_", "-"), required=key in required, default=argparse.SUPPRESS, **options)
    return root


def json_object(text):
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("""expected a JSON object such as '{"defocus_nm": 5}'""")
    return value


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["download"]:
        root = parser({})
        root.parse_args(argv)
        from omnimic import weights
        try:
            print(weights.path())
            print(weights.temview())
        except OSError as e:
            root.exit(1, f"omnimic download: {e}\n")
        return 0
    try:
        from plugin.server.server import mcp
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}. Install the mcp extra with uv sync --extra mcp.") from e
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    root = parser(tools)
    if not argv:
        root.print_help()
        return 2
    if not argv[0].startswith("-"):
        argv[0] = argv[0].replace("-", "_")  # find-defects works too
        if argv[0] not in (known := ["serve", "download", *tools]):
            root.error(f"unknown command {argv[0]}.{suggest(argv[0], known)}")
    args = vars(root.parse_args(argv))
    name = args.pop("command")
    if name == "serve":
        serve(tools, args["port"])
        return 0
    as_json, port = args.pop("as_json") or not sys.stdout.isatty(), args.pop("port", None)
    if port:
        data, status = ask_server(tools[name], args, port)
    else:
        data, status = asyncio.run(call(tools[name], args))
        data.pop("live_view", None)  # that page ends with this command
    if status != 200:
        print(json.dumps(data) if as_json else f"omnimic {name}: {data['error']}", file=sys.stderr)
        return 1
    print(json.dumps(data) if as_json else "\n".join(readable(data)))
    return 0
