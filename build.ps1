# build.ps1 — Script de compilare OpenMini (Windows)
# Configură mediul pentru cgo cu clang + AVX2/FMA, apoi compilează.

param(
    [switch]$Release
)

# 1. Activează CGO și setează compilatorul C (calea scurtă 8.3 pentru a evita spațiul din "Program Files")
$env:CGO_ENABLED = "1"
$env:CC = "C:\PROGRA~1\LLVM\bin\clang.exe"

# Flaguri C: AVX2 + FMA + optimizare
if ($Release) {
    $env:CGO_CFLAGS = "-march=haswell -O3 -Wall"
    $env:CGO_LDFLAGS = "-O3"
} else {
    $env:CGO_CFLAGS = "-march=haswell -O2 -g -Wall"
    $env:CGO_LDFLAGS = "-O2 -g"
}

Write-Host "CC=$env:CC"
Write-Host "CGO_ENABLED=$env:CGO_ENABLED"
Write-Host "CGO_CFLAGS=$env:CGO_CFLAGS"

# 2. Descarcă dependențele Go
Write-Host "`n==> go mod tidy ..."
go mod tidy

# 3. Compilează toate pachetele Go (fără C, doar verificare sintactică)
Write-Host "`n==> go build ./pkg/... ./cmd/..."
go build ./pkg/... ./cmd/...

if ($LASTEXITCODE -ne 0) {
    Write-Error "Compilarea Go a eșuat."
    exit 1
}

# 4. Compilează daemonul (cu cgo → necesită clang)
Write-Host "`n==> go build ./cmd/openminid ..."
go build -o openminid.exe ./cmd/openminid

if ($LASTEXITCODE -ne 0) {
    Write-Error "Compilarea openminid a eșuat."
    exit 1
}

Write-Host "`n==> go build ./cmd/openmini ..."
go build -o openmini.exe ./cmd/openmini

if ($LASTEXITCODE -ne 0) {
    Write-Error "Compilarea openmini a eșuat."
    exit 1
}

Write-Host "`n==> Compilare finalizată cu succes: openminid.exe și openmini.exe" -ForegroundColor Green
