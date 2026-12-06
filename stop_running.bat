@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "PORT=8899"
set "PID="
set "PROC_NAME=未知进程"

title 释放端口 "%PORT%"

echo.
echo [1/3] 正在检查端口 "%PORT%" 是否被占用...

:: 使用 netstat 查找监听 / 绑定状态下的 PID
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING" /c:":%PORT% .*BOUND" 2^>nul') do (
    set "PID=%%a"
)

if not defined PID (
    echo [结果] 端口 "%PORT%" 当前未被占用，操作已取消。
    echo.
    goto end
)

echo [2/3] 已发现占用进程，正在获取详细信息...

:: 获取进程名
for /f "tokens=1 delims= " %%n in ('tasklist /FI "PID eq %PID%" /NH 2^>nul') do set "PROC_NAME=%%n"

echo [信息] PID: "%PID%"
echo [信息] 进程名: "%PROC_NAME%"
echo.

echo [3/3] 正在强制终止进程...
taskkill /F /PID "%PID%" >nul 2>&1

if "%errorlevel%" equ "0" (
    echo [成功] 进程 "%PID%" ("%PROC_NAME%") 已终止。
    echo [成功] 端口 "%PORT%" 已成功释放。
) else (
    echo [失败] 进程终止失败。
)

echo.
:end
pause
exit /b
