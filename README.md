# ML-Cep-
ML cep by muhammad Omer 

https://drive.google.com/drive/folders/1hv_M5PMIwdKY_tGBKtdTpQPs6FDVCF5y?usp=sharing

PULSE ECG LAB - DOCKER EDITION

Windows quick start
1. Install Docker Desktop on the destination PC and start its Linux container engine.
   https://www.docker.com/products/docker-desktop/
   On Windows, Docker Desktop may require virtualization, WSL 2 and a reboot.
2. Extract the entire archive. Keep the dashboard and Group01_ECG_IEEE folders together.
3. Double-click Start-Docker.cmd. Leave the terminal open during the first build.
   Internet is required for the base image and packages. Python runs inside Docker.
4. The script opens http://127.0.0.1:8518 after the health check passes.
   If needed, open that address manually on the same PC.
5. Finish training before stopping. Double-click Stop-Docker.cmd to shut down.

Command line on Windows, macOS or Linux
Run these from the folder containing compose.yaml using Docker Compose v2.

    docker compose up --build -d --wait
    docker compose logs --tail 50
    docker compose down

For subsequent starts without rebuilding or downloading the image:

    docker compose up --no-build --pull never -d --wait

Troubleshooting
- If port 8518 is busy, create a file called .env beside compose.yaml with one line
  ECG_PORT=8520
  Then run docker compose up -d --wait and open http://127.0.0.1:8520.
- After editing source files, use docker compose up --build -d --wait.
- To repeat the included checks, run docker compose exec dashboard python check_dashboard.py
- If the build is killed while testing, increase Docker Desktop memory and retry.
- This package targets Linux containers. For offline transfers use matching CPU architectures.

What is included
The image contains the original models and scores, verified MIT-BIH recordings,
three completed dashboard runs and code for all nine pages. The original report
and viva guide are outside the image. Report regeneration tools are not included.
No training or downloads of ECG recordings are needed to demonstrate the app.
MIT-BIH Arrhythmia Database, Moody and Mark, version 1.0.0, PhysioNet
https://physionet.org/content/mitdb/1.0.0/ (ODC Attribution License v1.0).

Storage
Docker initializes the experiments volume with the three included runs on first
use. Later training writes to this volume, separate from the baseline and from
files on the host. Ordinary stops and rebuilds keep the volume. Do not remove
the volume or use down -v if you want to keep experiments. A fresh volume
starts with the bundled examples again. Permanent deletion acts on the volume,
not the separate copy in the image or the source archive.

Offline transfer after a successful build on a connected computer
1. Run docker compose build on the connected machine.
2. Run docker image save -o pulse-ecg-image.tar pulse-ecg:1.0
3. Copy the tar and this extracted package to the other PC with Docker ready.
4. From the package folder, run docker image load -i pulse-ecg-image.tar
5. Run docker compose up --no-build --pull never -d --wait
The tar contains the image and bundled runs, not later changes in the volume.
