@echo off
rem What GitHub runs for Windows: compiles both programs and runs every *.test.cjs here. A new .cs file goes in the list below and in build.cmd.
setlocal
cd /d "%~dp0"
set "PATH=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319;%PATH%"
csc /nologo /target:winexe /codepage:65001 /lib:%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\WPF /r:PresentationCore.dll /r:PresentationFramework.dll /r:WindowsBase.dll /r:System.Xaml.dll /r:System.Web.Extensions.dll /win32manifest:app.manifest /win32icon:MOV3D.ico /out:"%TEMP%\MOV3D-check.exe" App.cs Text.cs Theme.cs Engine.cs Preview.cs Objects.cs Jobs.cs People.cs Depth.cs Range.cs Manual.cs || exit /b 1
csc /nologo /target:winexe /codepage:65001 /r:Microsoft.CSharp.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Core.dll /win32icon:MOV3D.ico /out:"%TEMP%\MOV3D-Setup-check.exe" Setup.cs || exit /b 1
csc /nologo /target:winexe /codepage:65001 /r:Microsoft.CSharp.dll /r:System.Windows.Forms.dll /r:System.Core.dll /win32icon:MOV3D.ico /out:"%TEMP%\MOV3D-Uninstall-check.exe" Uninstall.cs || exit /b 1
node --test
