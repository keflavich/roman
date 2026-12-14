#!/bin/bash
# Keep the Nexus Jupyter server from its 30-minute no-activity shutdown while processing runs.
# One authenticated API request every 4 min refreshes the server's last_activity.
# Stop: touch ~/gc1054/STOP_KEEPALIVE  (or kill the PID in ~/gc1054/keepalive.pid)
B=http://127.0.0.1:8888${JUPYTERHUB_SERVICE_PREFIX}
echo $$ > ~/gc1054/keepalive.pid
rm -f ~/gc1054/STOP_KEEPALIVE
while [ ! -e ~/gc1054/STOP_KEEPALIVE ]; do
  code=$(curl -s -m 20 -o /dev/null -w '%{http_code}' -H "Authorization: token $JUPYTERHUB_API_TOKEN" "${B}api/contents/gc1054?content=0")
  la=$(curl -s -m 20 -H "Authorization: token $JUPYTERHUB_API_TOKEN" "${B}api/status" | grep -o '"last_activity": "[^"]*"' | cut -d'"' -f4)
  echo "$(date -u +%FT%TZ) ping=$code server_last_activity=$la" >> ~/gc1054/keepalive.log
  tail -n 200 ~/gc1054/keepalive.log > ~/gc1054/keepalive.log.tmp && mv ~/gc1054/keepalive.log.tmp ~/gc1054/keepalive.log
  sleep 240
done
echo "$(date -u +%FT%TZ) stopped" >> ~/gc1054/keepalive.log
