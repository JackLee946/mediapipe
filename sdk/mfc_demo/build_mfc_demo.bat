@echo off
rem Builds the AI SDK MFC demo into <sdkroot>\bin\AiSdkDemo.exe
rem (next to the SDK DLLs, so no PATH setup is needed to run it).
rem
rem Toolchain: VS2022 cl.exe (E:\VS2022BT) + VS2019 ATL/MFC headers and import
rem libraries (the VS2022 Build Tools install here does not include ATL/MFC).
rem The live camera preview uses OpenCV videoio (opencv_world3410).
rem
rem SDK layout (either in sdk-dist\demo\mfc_demo or sdk-dist\mfc_demo):
rem   <sdkroot>\include\ai_sdk\*.h  - SDK headers
rem   <sdkroot>\include\opencv2\... - OpenCV headers (for the camera preview)
rem   <sdkroot>\lib\aisdk_*.lib     - import libraries (for aisdk_*.dll)
rem   <sdkroot>\lib\opencv_world3410.lib - OpenCV import library
rem   <sdkroot>\bin\aisdk_*.dll     - runtime DLLs

setlocal
set "VS2022=E:\VS2022BT"
set "VS2019_ATLMFC=C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Tools\MSVC\14.29.30133\atlmfc"

if not exist "%VS2022%\VC\Auxiliary\Build\vcvars64.bat" (
  echo [FAIL] VS2022 Build Tools not found at "%VS2022%"
  exit /b 1
)
if not exist "%VS2019_ATLMFC%\include\afxwin.h" (
  echo [FAIL] VS2019 ATL/MFC headers not found at "%VS2019_ATLMFC%"
  exit /b 1
)

cd /d "%~dp0"

set "SDKROOT="
if exist "..\include\ai_sdk\common.h" set "SDKROOT=.."
if not defined SDKROOT if exist "..\..\include\ai_sdk\common.h" set "SDKROOT=..\.."
if not defined SDKROOT if exist "..\..\..\include\ai_sdk\common.h" set "SDKROOT=..\..\.."
if not defined SDKROOT (
  echo [FAIL] ai_sdk\common.h not found in ..\, ..\..\ or ..\..\..\
  exit /b 1
)
if not exist "%SDKROOT%\lib\aisdk_vision.lib" (
  echo [FAIL] import libraries not found under "%SDKROOT%\lib"
  exit /b 1
)

rem OpenCV (videoio) is used for the live camera preview. Prefer the copy in
rem the SDK distribution; fall back to the local MediaPipe deps checkout.
set "OCV_INC="
set "OCV_LIB="
if exist "%SDKROOT%\include\opencv2\videoio.hpp" set "OCV_INC=%SDKROOT%\include"
if exist "%SDKROOT%\lib\opencv_world3410.lib" set "OCV_LIB=%SDKROOT%\lib\opencv_world3410.lib"
if not defined OCV_INC if exist "E:\git\AI-Media\deps\opencv\build\include\opencv2\videoio.hpp" set "OCV_INC=E:\git\AI-Media\deps\opencv\build\include"
if not defined OCV_LIB if exist "E:\git\AI-Media\deps\opencv\build\x64\vc15\lib\opencv_world3410.lib" set "OCV_LIB=E:\git\AI-Media\deps\opencv\build\x64\vc15\lib\opencv_world3410.lib"
if not defined OCV_INC (
  echo [FAIL] OpenCV headers not found ^(expected %SDKROOT%\include\opencv2 ^)
  exit /b 1
)
if not defined OCV_LIB (
  echo [FAIL] OpenCV import library not found ^(expected %SDKROOT%\lib\opencv_world3410.lib^)
  exit /b 1
)

call "%VS2022%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "LIB=%VS2019_ATLMFC%\lib\x64;%LIB%"

if not exist "%SDKROOT%\bin" mkdir "%SDKROOT%\bin"
if not exist obj mkdir obj
cl /nologo /std:c++17 /EHsc /MD /O2 /W3 /utf-8 ^
  /DUNICODE /D_UNICODE /D_AFXDLL /D_WIN32_WINNT=0x0A00 ^
  /I"%VS2019_ATLMFC%\include" ^
  /I"%SDKROOT%\include" ^
  /I"%OCV_INC%" ^
  AiSdkDemo.cpp ^
  /Fo:obj\AiSdkDemo.obj ^
  /Fe:"%SDKROOT%\bin\AiSdkDemo.exe" /link ^
  /SUBSYSTEM:WINDOWS /ENTRY:wWinMainCRTStartup ^
  "%SDKROOT%\lib\aisdk_vision.lib" ^
  "%SDKROOT%\lib\aisdk_audio.lib" ^
  "%SDKROOT%\lib\aisdk_text.lib" ^
  "%OCV_LIB%" ^
  mfc140u.lib
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
echo BUILD OK: %SDKROOT%\bin\AiSdkDemo.exe
endlocal
