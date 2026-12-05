#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Installing Docker & Compose plugin ==="
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git iptables-persistent
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

echo "=== 2. Opening ports 80 and 443 in Ubuntu firewall ==="
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT || true
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT || true
sudo netfilter-persistent save || true

echo "=== 3. Cloning / Updating Auto_ML_GUI ==="
if [ -d "$HOME/Auto_ML_GUI" ]; then
  cd "$HOME/Auto_ML_GUI"
  git pull origin main
else
  git clone https://github.com/Susovan07-Slice/Auto_ML_GUI.git "$HOME/Auto_ML_GUI"
  cd "$HOME/Auto_ML_GUI"
fi

echo "=== 4. Building and starting AutoML Workbench (24/7) ==="
sudo docker compose up -d --build

echo ""
echo "Done! Verify locally with: curl http://localhost/api/health"
echo "Open in browser: http://$(curl -s ifconfig.me)/"

