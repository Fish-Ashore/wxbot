@echo off
rem 微信群 AI 客服机器人 —— 常驻启动（崩溃自动重启）
rem 用法：双击本文件，或双击它的快捷方式。关闭窗口即停止机器人。
chcp 65001 >nul
cd /d "%~dp0"

if not exist logs mkdir logs

:loop
echo [%date% %time%] 启动机器人 >> logs\console.log
".venv\Scripts\python.exe" main.py >> logs\console.log 2>&1
set code=%errorlevel%
echo [%date% %time%] 机器人退出（代码 %code%） >> logs\console.log

rem 退出码 2 = 配置/密钥问题，重试也没用，直接停下让人看日志
if "%code%"=="2" (
    echo.
    echo 配置有问题，已停止。请看 logs\console.log 或直接运行 python main.py 查看原因。
    pause
    goto end
)

echo 5 秒后自动重启（Ctrl+C 可中止）...
timeout /t 5 /nobreak >nul
goto loop

:end
