#!/bin/bash
# Prepare a Vast.ai sar-airsim container for multi-UAV SAR missions.
# Pulls the LandscapeMountains environment from Docker Hub
# (abdulmannan617/airsim-landscape-mountains) via the registry API, no docker needed.
set -e
REPO=abdulmannan617/airsim-landscape-mountains
DEST=/opt/AirSim/LandscapeMountains

command -v nc >/dev/null || (apt-get update -qq && apt-get install -y -qq netcat-openbsd >/dev/null)

if [ ! -x "$DEST/LinuxNoEditor/LandscapeMountains.sh" ]; then
    echo "Fetching $REPO from Docker Hub..."
    TOKEN=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$REPO:pull" |
            python3 -c 'import json,sys;print(json.load(sys.stdin)["token"])')
    ACCEPT='application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json'
    reg() { curl -sL -H "Authorization: Bearer $TOKEN" -H "Accept: $ACCEPT" "https://registry-1.docker.io/v2/$REPO/$1"; }
    MAN=$(reg manifests/latest)
    DIGEST=$(echo "$MAN" | python3 -c '
import json,sys
m=json.load(sys.stdin)
if "manifests" in m:
    print([x["digest"] for x in m["manifests"] if x.get("platform",{}).get("architecture")=="amd64"][0])
else:
    print("")')
    [ -n "$DIGEST" ] && MAN=$(reg manifests/$DIGEST)
    LAYER=$(echo "$MAN" | python3 -c 'import json,sys;print(max(json.load(sys.stdin)["layers"],key=lambda l:l["size"])["digest"])')
    echo "Downloading layer $LAYER..."
    reg blobs/$LAYER | tar xz -C /
    chown -R airsim:airsim "$DEST"
fi
ls "$DEST/LinuxNoEditor/LandscapeMountains.sh"

cat > /workspace/run_airsim.sh <<'EOF'
#!/bin/bash
# Usage: run_airsim.sh SETTINGS.json   (restarts AirSim LandscapeMountains)
set -e
cp "$1" /home/airsim/Documents/AirSim/settings.json
chown airsim:airsim /home/airsim/Documents/AirSim/settings.json
pgrep -f "Xvfb :99" >/dev/null || (Xvfb :99 -screen 0 1920x1080x24 +extension GLX +render -noreset >/dev/null 2>&1 &)
pkill -9 -f LandscapeMountains 2>/dev/null || true
sleep 3
su - airsim -c "export DISPLAY=:99 HOME=/home/airsim; cd /opt/AirSim/LandscapeMountains/LinuxNoEditor && nohup ./LandscapeMountains.sh -RenderOffScreen -nosound > /tmp/airsim.log 2>&1 < /dev/null &" < /dev/null > /dev/null 2>&1
for i in $(seq 1 180); do
    nc -z localhost 41451 2>/dev/null && { sleep 5; echo "AirSim ready after ${i}s"; exit 0; }
    sleep 1
done
echo "AirSim failed to start"; tail -20 /tmp/airsim.log; exit 1
EOF
chmod +x /workspace/run_airsim.sh
mkdir -p /home/airsim/Documents/AirSim /workspace/videos && chown -R airsim:airsim /home/airsim/Documents
echo SETUP_OK
