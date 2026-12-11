import re
import sys
import gzip

from pathlib      import Path
from math         import isfinite
from io           import StringIO
from urllib.error import HTTPError
from html.parser  import HTMLParser
from http.client  import HTTPException
from tempfile     import NamedTemporaryFile

from urllib.request import Request, urlopen
from urllib.parse   import unquote, urljoin, urlsplit

from zlib import error as ZlibError


CATALOG_URL = "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp.html"

INDEX_URL     = urljoin(CATALOG_URL, "tsp/tspindex.html")
SOLUTIONS_URL = urljoin(INDEX_URL  , "TSP-BEST.html"    )

DESTINATION = Path(__file__).resolve().parents[1] / "instances" / "tsplib"

GEOMETRIC_TYPES = {"EUC_2D", "CEIL_2D"    , "ATT"   , "GEO"     }
LOAD_ERRORS     = (OSError , HTTPException, EOFError, ValueError, ZlibError)

EXCLUDED_FILES = {"linhp318.tsp", "linhp138.tsp"}


class TspLinks(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__()

        self.base_url             = base_url
        self.urls: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        href = dict(attrs).get("href") if tag == "a" else None

        if not href:
            return

        url   = urljoin (self.base_url, href)
        parts = urlsplit(url)

        filename = unquote(parts.path.rsplit("/", 1)[-1])

        if parts.scheme not in {"http", "https"}:
            return

        if any(separator in filename for separator in ("/", "\\", "\0")):
            return

        if filename.lower().endswith(".tsp.gz"):
            filename = filename[:-3]
        if filename.lower().endswith(".tsp"   ):
            self.urls.setdefault(filename, url)


def open_url(url: str):
    request = Request(
        url,

        headers={
            "User-Agent" : "metaheuristic-tsplib-loader/1.0"
        },
    )

    return urlopen(request, timeout=60)


def discover_tsp_urls() -> tuple[dict[str, str], bool]:
    used_index = False

    try:
        response = open_url(CATALOG_URL)
    except HTTPError as error:
        if error.code not in {404, 410}:
            raise

        error.close()

        response   = open_url(INDEX_URL)
        used_index = True

    with response:
        links = TspLinks(response.geturl())

        links.feed (response.read().decode("latin-1"))
        links.close()

    if not links.urls:
        raise ValueError(f"No .tsp or .tsp.gz links found at {links.base_url}")

    return links.urls, used_index


def add_missing_tsp_urls(urls: dict[str, str]) -> None:
    with open_url(SOLUTIONS_URL) as response:
        base_url = response.geturl()
        html     = response.read  ().decode("latin-1")

    names = re.findall(r"<li\b[^>]*>\s*(?:<[^>]+>\s*)*([a-z0-9_-]+)\s*:\s*\d", html, re.I)

    if not names:
        raise ValueError("No instance names found")

    for name in names:
        urls.setdefault(f"{name}.tsp", urljoin(base_url, f"{name}.tsp.gz"))


def fetch_tsp(url: str) -> bytes:
    with open_url(url) as response:
        payload = response.read()

    if unquote(urlsplit(url).path).lower().endswith(".gz"):
        return gzip.decompress(payload)

    return payload


def is_geometric_tsp(payload: bytes) -> bool:
    """Check eligibility and reject incomplete coordinate data"""

    lines = (
        line.strip()
        for line in StringIO(payload.decode("latin-1"), newline=None)
    )

    headers = {}
    section = ""

    for line in lines:
        marker = line.upper()

        if marker == "EOF":
            break

        if marker.endswith("_SECTION"):
            section = marker

            if section == "NODE_COORD_SECTION":
                break
        elif not section:
            fields = line.replace(":", " ", 1).split(maxsplit=1)

            if len(fields) == 2:
                key, value = fields

                headers[key.upper()] = value.upper()

    if not headers.keys() & {"NAME", "TYPE", "EDGE_WEIGHT_TYPE", "DIMENSION"}:
        raise ValueError("Missing TSPLIB header")

    if headers.get("TYPE") != "TSP" or headers.get("EDGE_WEIGHT_TYPE") not in GEOMETRIC_TYPES:
        return False

    if section != "NODE_COORD_SECTION":
        return False

    dimension = int(headers.get("DIMENSION", "0"))
    nodes     = set()

    for line in lines:
        if not line:
            continue

        marker = line.upper()
        if marker == "EOF" or marker.endswith("_SECTION"):
            break

        node, x, y = line.split()

        node_id = int(node)
        if node_id in nodes or not 1 <= node_id <= dimension:
            raise ValueError(f"Invalid or duplicate node number {node_id}")

        if not (isfinite(float(x)) and isfinite(float(y))):
            raise ValueError(f"Invalid node coordinate row {line!r}")

        nodes.add(node_id)

    if dimension <= 0 or len(nodes) != dimension:
        raise ValueError(f"Expected {dimension} node coordinates, found {len(nodes)}")

    return True


def load_instance(path: Path, url: str) -> str:
    if path.name.lower() in EXCLUDED_FILES:
        return "discarded"

    try:
        if is_geometric_tsp(path.read_bytes()):
            return "reused"
    except (OSError, ValueError):
        pass

    payload = fetch_tsp(url)
    if not is_geometric_tsp(payload):
        return "discarded"

    with NamedTemporaryFile(
        dir            =path.parent,
        delete_on_close=False      ,
    ) as temporary:
        temporary.write(payload)
        temporary.close()

        Path(temporary.name).replace(path)

    return "downloaded"


def main() -> int:
    counts = dict.fromkeys(("downloaded", "reused", "discarded", "failed"), 0)

    try:
        urls, used_index = discover_tsp_urls()

        DESTINATION.mkdir(parents=True, exist_ok=True)
    except LOAD_ERRORS as error:
        print(f"TSPLIB95 setup failed for {CATALOG_URL}: {error}", file=sys.stderr)

        counts["failed"] += 1
    else:
        if used_index:
            try:
                add_missing_tsp_urls(urls)
            except LOAD_ERRORS as error:
                print(f"Failed to read {SOLUTIONS_URL}: {error}", file=sys.stderr)

                counts["failed"] += 1

        for filename, url in sorted(urls.items()):
            try:
                counts[load_instance(DESTINATION / filename, url)] += 1
            except LOAD_ERRORS as error:
                print(f"Failed to load {filename} from {url}: {error}", file=sys.stderr)

                counts["failed"] += 1

    print("TSPLIB95: " + ", ".join(f"{count} {status}" for status, count in counts.items()))

    return int(counts["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
