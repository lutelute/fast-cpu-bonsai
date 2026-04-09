#!/bin/bash
# Set up Bonsai llama-server as a persistent service.
#
# Usage:
#   sudo bash setup_server.sh /path/to/llama-server /path/to/model.gguf [port] [threads]
#
# Creates a systemd service (Linux) or launchd plist (macOS).

set -e

LLAMA_SERVER="${1:?Usage: $0 <llama-server> <model.gguf> [port] [threads]}"
MODEL="${2:?Usage: $0 <llama-server> <model.gguf> [port] [threads]}"
PORT="${3:-8090}"
THREADS="${4:-$(nproc)}"
GPU_LAYERS="${5:-0}"

echo "=== Bonsai Server Setup ==="
echo "Binary:  $LLAMA_SERVER"
echo "Model:   $MODEL"
echo "Port:    $PORT"
echo "Threads: $THREADS"
echo "GPU layers: $GPU_LAYERS"
echo ""

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    # Linux: systemd
    SERVICE_FILE="/etc/systemd/system/bonsai-server.service"
    cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Bonsai LLM Server (llama-server)
After=network.target

[Service]
Type=simple
ExecStart=$LLAMA_SERVER -m $MODEL --host 0.0.0.0 --port $PORT -t $THREADS -ngl $GPU_LAYERS -c 8192
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

    systemctl daemon-reload
    systemctl enable bonsai-server
    systemctl start bonsai-server
    echo "Started bonsai-server.service on port $PORT"
    echo "  Status: systemctl status bonsai-server"
    echo "  Logs:   journalctl -u bonsai-server -f"

elif [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS: launchd
    PLIST="$HOME/Library/LaunchAgents/com.bonsai.server.plist"
    cat > "$PLIST" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.bonsai.server</string>
    <key>ProgramArguments</key>
    <array>
        <string>$LLAMA_SERVER</string>
        <string>-m</string>
        <string>$MODEL</string>
        <string>--host</string>
        <string>0.0.0.0</string>
        <string>--port</string>
        <string>$PORT</string>
        <string>-t</string>
        <string>$THREADS</string>
        <string>-ngl</string>
        <string>$GPU_LAYERS</string>
        <string>-c</string>
        <string>8192</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/bonsai-server.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/bonsai-server.log</string>
</dict>
</plist>
EOF

    launchctl load "$PLIST"
    echo "Started bonsai-server on port $PORT"
    echo "  Logs: tail -f /tmp/bonsai-server.log"
    echo "  Stop: launchctl unload $PLIST"
else
    echo "Unsupported OS: $OSTYPE"
    echo "Start manually:"
    echo "  $LLAMA_SERVER -m $MODEL --host 0.0.0.0 --port $PORT -t $THREADS -ngl $GPU_LAYERS -c 8192"
fi
