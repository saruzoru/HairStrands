@echo off
setlocal
if not defined VCPKG_ROOT (
  echo Set VCPKG_ROOT to your vcpkg checkout.
  exit /b 1
)
if not defined HS_COMMONLIB_DIR set "HS_COMMONLIB_DIR=%~dp0extern\CommonLibSSE-NG"
cmake -S "%~dp0." -B "%~dp0build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DHS_COMMONLIB_DIR=%HS_COMMONLIB_DIR%" "-DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows-static-md %* || exit /b 1
cmake --build "%~dp0build" --target HairStrands -j 4 || exit /b 1
