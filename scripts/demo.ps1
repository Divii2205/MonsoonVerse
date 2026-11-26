# Start the server and the dashboard together in the dev container, then open http://localhost:8501
#   .\scripts\demo.ps1          (Ctrl+C to stop)
$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Data = if ($env:MONSOON_DATA_HOST) { $env:MONSOON_DATA_HOST } else { (Resolve-Path "$Repo\..").Path }
Write-Output "App: http://localhost:8501   Analyst dashboard: http://localhost:8502   (server API: http://localhost:8000)"
docker run --rm -it -p 8000:8000 -p 8501:8501 -p 8502:8502 -v "${Repo}:/work:ro" -v "${Data}:/data:ro" -w /work -e PYTHONPATH=/work `
    monsoonverse-dev sh -c "python serve.py --port 8000 & python -m web.app --port 8501 & streamlit run dashboard/app.py --server.port 8502 --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"
