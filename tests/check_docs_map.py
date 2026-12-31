"""Check the built documentation map under the GitHub Pages project prefix."""

import re
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
from urllib.parse import urljoin
from urllib.request import urlopen


def test_docs_map(tmp_path: Path) -> None:
    prefix = "causal_inference_prodlift"
    (tmp_path / prefix).symlink_to(Path("build/docs/html").resolve(), target_is_directory=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            root = f"http://127.0.0.1:{server.server_port}/{prefix}/"
            with urlopen(root + "llms.txt", timeout=5) as response:
                assert response.status == 200
                content = response.read()
            assert content == Path("docs/llms.txt").read_bytes()
            links = re.findall(r"\]\(([^)]+)\)", content.decode("utf-8"))
            assert links
            for link in links:
                url = urljoin(root, link)
                assert url.startswith(root)
                with urlopen(url, timeout=5) as response:
                    assert response.status == 200
        finally:
            server.shutdown()
            thread.join()
