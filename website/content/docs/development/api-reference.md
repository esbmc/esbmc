---
title: API Reference
---

ESBMC's C++ classes and methods are documented inline with
[Doxygen](https://www.doxygen.nl/) comments in the header files. The generated
API reference is published at
[esbmc.github.io/docs/api](https://esbmc.github.io/docs/api). Every push to
`master` triggers a redeploy of the website (`.github/workflows/ci-master.yml`
dispatches `deploy-site` to the `esbmc/esbmc.github.io` repository), and the
deploy runs `scripts/gen-docs.sh` to publish the reference under `/docs/api`.

> [!NOTE]
> Markup coverage is partial — only a limited number of classes carry Doxygen
> comments so far. Contributions that document more of the API are welcome.

## Build it locally

Install `doxygen` and `graphviz`, then generate the HTML from the repository
root. Every method reads the single `.config/Doxyfile`.

{{< tabs >}}

{{< tab name="Script" >}}
```sh
scripts/gen-docs.sh
```
This is what the CMake target and the website deploy run. It stamps the version
from `CMakeLists.txt` into `PROJECT_NUMBER` and writes to `docs/html`; open
`docs/html/index.html`.
{{< /tab >}}

{{< tab name="Via CMake" >}}
```sh
cmake -GNinja -Bbuild -S. -DBUILD_DOC=On
ninja -C build docs
```
The `docs` target runs `scripts/gen-docs.sh` and writes to `docs/html`.
{{< /tab >}}

{{< tab name="Doxygen directly" >}}
```sh
doxygen .config/Doxyfile
```
The output is the same except that the version number is missing.
{{< /tab >}}

{{< /tabs >}}
