@echo off
echo ============================================
echo  INSTALACION Y EJECUCION DEL PROYECTO
echo  Deteccion de Fraude en Tarjetas - UAL
echo ============================================
echo.

REM Instalar dependencias
echo [1/2] Instalando librerias Python...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR instalando dependencias. Verifica tu entorno Python.
    pause
    exit /b 1
)

echo.
echo [2/2] Ejecutando el proyecto...
python main.py

echo.
echo Proceso completado. Las figuras estan en la carpeta "figuras/"
pause
