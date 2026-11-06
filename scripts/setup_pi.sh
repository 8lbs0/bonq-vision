#!/usr/bin/env bash
# One-shot, re-runnable setup for a fresh Raspberry Pi OS Lite (trixie, 64-bit) on the Pi 5.
#   cd ~/bonq-vision && ./scripts/setup_pi.sh
# Installs system packages, enables UART/I2C for the flight controller and rangefinder,
# builds the Python venv and installs the bonq-vision CLI + systemd unit (not enabled).
# Re-run it after changing systemd/bonq-vision.service: the installed unit is a rendered copy.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$REPO/.venv"

echo "== apt packages"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get -y -q -o Dpkg::Options::=--force-confold full-upgrade
sudo DEBIAN_FRONTEND=noninteractive apt-get -y -q install \
    git tmux htop btop vim curl wget unzip rsync \
    v4l-utils ffmpeg rpicam-apps-lite libcamera-tools \
    python3-venv python3-pip python3-dev python3-opencv python3-numpy python3-picamera2 python3-yaml \
    i2c-tools minicom build-essential cmake

echo "== groups (camera, serial, i2c)"
sudo usermod -aG video,dialout,i2c,gpio "$USER" || true

echo "== interfaces"
# UART0 on GPIO14/15 for MAVLink to the flight controller, no login console on it.
sudo raspi-config nonint do_serial_cons 1
sudo raspi-config nonint do_serial_hw 0
sudo raspi-config nonint do_i2c 0
CFG=/boot/firmware/config.txt
grep -q '^dtparam=uart0=on' "$CFG" || echo 'dtparam=uart0=on' | sudo tee -a "$CFG" >/dev/null

echo "== python venv"
if [ ! -d "$VENV" ]; then
    python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -e "$REPO[dev]"
# NCNN is the fastest CPU backend on the Pi; its wheel is optional, ONNX Runtime is the fallback.
"$VENV/bin/pip" install -q ncnn || echo "!! ncnn wheel unavailable, using ONNX Runtime only"
sudo ln -sf "$VENV/bin/bonq-vision" /usr/local/bin/bonq-vision
mkdir -p "$REPO/data"   # detection logs / recordings (not in git)

echo "== systemd unit (installed, not enabled)"
sed "s#@REPO@#$REPO#g; s#@USER@#$USER#g" "$REPO/systemd/bonq-vision.service" \
    | sudo tee /etc/systemd/system/bonq-vision.service >/dev/null
sudo systemctl daemon-reload

echo "== git: allow 'git push pi main' from the laptop to update this checkout"
git -C "$REPO" config receive.denyCurrentBranch updateInstead

"$VENV/bin/python" - <<'PY'
import cv2, numpy, onnxruntime
print("opencv", cv2.__version__, "| numpy", numpy.__version__, "| onnxruntime", onnxruntime.__version__)
try:
    import ncnn; print("ncnn", ncnn.__version__)
except ImportError:
    print("ncnn not installed")
PY
echo "done. Reboot once so the group and UART changes take effect: sudo reboot"
