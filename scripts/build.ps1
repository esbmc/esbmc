param([ValidateSet("On", "Off")][string]$Testing = "On")

Write-Host "Set TLS1.2"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor "Tls12"
choco install -y nsis.portable --ignore-checksums &&
./scripts/winflexbison_install.ps1

od.exe --version &&

vcpkg.exe integrate install
if ($LASTEXITCODE -ne 0) { exit 1 }

# A Boost port's source rename can fail on the runner ("file RENAME failed ...
# The parameter is incorrect"); vcpkg keeps the ports it built, so another
# attempt resumes from the one that failed.
$boost = "filesystem", "dll", "multiprecision", "date-time", "test",
  "multi-index", "crc", "property-tree", "process", "uuid", "program-options",
  "iostreams" | ForEach-Object { "boost-${_}:x64-windows-static" }
foreach ($attempt in 1..3) {
  vcpkg.exe install @boost
  if ($LASTEXITCODE -eq 0) { break }
  if ($attempt -eq 3) { exit 1 }
}

# cl.exe compiles the files of a project in parallel.
$env:CL = "/MP"

mkdir build &&
cd build &&
cmake.exe .. -A x64 -DVCPKG_TARGET_TRIPLET=x64-windows-static -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake -DENABLE_REGRESSION="$Testing" -DBUILD_TESTING="$Testing" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX:PATH=C:/deps/esbmc -DENABLE_PYTHON_FRONTEND=On -DENABLE_SOLIDITY_FRONTEND=On -DENABLE_JIMPLE_FRONTEND=On -DDOWNLOAD_DEPENDENCIES=On -DENABLE_Z3=ON -DENABLE_SMTLIB=OFF &&
cmake --build . --target INSTALL  --config RelWithDebInfo
