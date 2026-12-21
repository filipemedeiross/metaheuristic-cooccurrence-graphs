"""Download the 2026H1 CCPMP instances, municipal names and official IBGE meshes"""

import gzip

from pathlib        import Path
from urllib.request import Request, urlopen
from tempfile       import TemporaryDirectory


DIRECTORY = Path(__file__).resolve().parents[1] / "instances" / "cnes"

REVISION = "ad8eadb461ed7a6a3bc72e290ebf94b4424534b1"

DATA_URL = f"https://raw.githubusercontent.com/filipemedeiross/robotic-telesurgery-location-optimization/{REVISION}/data"
MESH_URL =  "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?formato=application/vnd.geo%2Bjson&qualidade=minima&intrarregiao="


def main() -> None:
    files = {
        name : f"{DATA_URL}/{name}"
        for name in (
            "ccpmp_restricted_2026H1.txt"                                ,
            "ccpmp_standard_2026H1.txt"                                  ,
            "municipal_data_2026_first_half.csv"                         ,
            "cnes_telesurgery_candidate_municipalities_brazil_202606.csv",
        )
    }

    files.update(
        {
            "municipalities.geojson" : MESH_URL + "municipio",
            "states.geojson"         : MESH_URL + "UF"       ,
        }
    )

    DIRECTORY.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=DIRECTORY) as temporary:
        for name, url in files.items():
            target = DIRECTORY / name

            if target.is_file():
                continue

            print(f"Downloading {name}", flush=True)

            with urlopen(
                Request(
                    url,

                    headers={
                        "User-Agent" : "cnes-pmedian/1.0",
                    }
                ),

                timeout=120,
            ) as response:
                data = response.read()

            staged = Path(temporary) / name

            staged.write_bytes(
                gzip.decompress     (data       )
                if   data.startswith(b"\x1f\x8b")
                else data
            )
            staged.replace(target)


if __name__ == "__main__":
    main()
