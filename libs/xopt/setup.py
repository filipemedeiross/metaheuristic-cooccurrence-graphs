from glob       import glob
from setuptools import setup

from pybind11.setup_helpers import Pybind11Extension, build_ext


setup(
    packages   =[],
    ext_modules=[
        Pybind11Extension(
            "xopt",

            [
                "src/python/module.cpp"    ,
                "src/pmedian/instance.cpp" ,
                "src/pmedian/evaluate.cpp" ,
                "src/kmedoids/kmedoids.cpp",
                "src/tools/trie.cpp"       ,
                "src/ts/ts.cpp"            ,
            ],

            depends=sorted(glob("src/**/*.h", recursive=True)),
            cxx_std=20,
        ),
    ],
    cmdclass={"build_ext": build_ext},
)
