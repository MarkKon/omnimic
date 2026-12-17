"""Runs the demo's steps once through a real MCP client and prints the times."""

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).parent
IMAGES = HERE / "images"


async def main() -> int:
    env = {k: v for k, v in os.environ.items() if k.startswith(("OMNIMIC_", "TEMVIEW_", "OMP_", "OPENBLAS_", "MKL_"))}
    server = StdioServerParameters(command=sys.executable, env=env, args=[str(HERE.parent / "plugin/server/server.py")])
    bad, t0 = 0, time.time()
    with tempfile.TemporaryDirectory() as out:
        async with stdio_client(server) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            print(f"server ready        {time.time() - t0:5.1f} s")
            for name, args in (("describe_image", {"image": str(IMAGES / "crystal_blurred_noisy.png")}), ("restore_image", {"image": str(IMAGES / "crystal_blurred_noisy.png"), "output_dir": out}),
                               ("clean_image", {"image": str(IMAGES / "crystal_true.png"), "output_dir": out}), ("microscope_start", {"output_dir": out}), ("microscope_read_lens", {"output_dir": out}),
                               ("microscope_adjust", {"apply_model_correction": True}), ("microscope_take_image", {"output_dir": out})):
                t = time.time()
                a = await s.call_tool(name, args)
                bad += bool(a.is_error)
                print(f"{name:20s}{time.time() - t:5.1f} s  {a.content[0].text if a.is_error else 'ok, ' + str(json.loads(a.content[0].text).get('count', '')) + ' defects' if name == 'clean_image' else 'ok'}")
    print("Ready for the demo." if not bad else "Not ready.")
    return bad


sys.exit(asyncio.run(main()))
