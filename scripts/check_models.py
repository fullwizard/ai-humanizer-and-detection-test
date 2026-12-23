"""List models available on the router (one-off check)."""
import json
import os
import ssl
import urllib.request

BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"

with open(SETTINGS) as f:
    key = json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]

ctx = ssl.create_default_context(cafile=CA)
req = urllib.request.Request(BASE_URL + "/models",
                             headers={"Authorization": f"Bearer {key}"})
data = json.load(urllib.request.urlopen(req, context=ctx))
for m in sorted(d["id"] for d in data["data"]):
    print(m)
