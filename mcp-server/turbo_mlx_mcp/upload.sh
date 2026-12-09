#!/bin/sh
# Uploads local pictures to the turbo-mlx server and prints, for each, the link to pass to edit_image,
# upscale_image, generate_video (first_frame / last_frame) or image_to_3d, with the picture's size:
#
#   ./upload.sh picture.jpg [more.png ...]
#   -> http://192.168.1.20:8765/files/upload-20261209-....jpg 1536x1024 picture.jpg
#
# A .safetensors file is a LoRA: it is stored on the server (kept until deleted) and the line printed is
# the name to pass in a generation's `loras`, with what it was trained for:
#
#   ./upload.sh my-style.safetensors
#   -> lora my-style (sdxl, 217 MB) my-style.safetensors
#
# A leading "@" (a chat client's file mention) is ignored. The token is read from $TURBO_MCP_TOKEN or
# ~/.config/turbo-mlx-mcp/token and never printed. Uploading the same picture again returns the same link.
# The server fills in its address when it serves this script (GET /upload.sh); $TURBO_MLX_URL overrides it.

SERVER="${TURBO_MLX_URL:-@SERVER_URL@}"
SERVER="${SERVER%/}"
case "$SERVER" in
  http://*|https://*) ;;
  *) echo "upload.sh: server address unknown: set TURBO_MLX_URL=http://<server>:8765" >&2; exit 2 ;;
esac
if [ $# -eq 0 ]; then
  echo "usage: ./upload.sh picture.jpg [more pictures or LoRA .safetensors files...]" >&2
  exit 2
fi

TOKEN_FILE="$HOME/.config/turbo-mlx-mcp/token"
if [ -z "$TURBO_MCP_TOKEN" ] && [ -r "$TOKEN_FILE" ]; then
  TURBO_MCP_TOKEN=$(tr -d ' \r\n' < "$TOKEN_FILE")
fi

status=0
for arg in "$@"; do
  file="${arg#@}"
  if [ ! -f "$file" ]; then
    echo "upload.sh: no such file: $file (ask the user for the picture's file name)" >&2
    status=1
    continue
  fi
  # The token goes to curl on stdin (as a config line), so it never shows in the process list.
  case "$file" in
    *.safetensors|*.SAFETENSORS)
      # A LoRA, streamed from the file (-T, not read into memory): its name (letters, digits, . _ - only) in the
      # query; up to an hour for a large one on a slow network.
      kind=lora
      lora_name=$(basename "$file" | tr -c 'A-Za-z0-9._\n-' '_')
      body=$(printf 'header = "Authorization: Bearer %s"\n' "$TURBO_MCP_TOKEN" |
             curl -sS -g --max-time 3600 -K - -w '\n%{http_code}' -X POST -T "$file" \
                  -H "Content-Type: application/octet-stream" "$SERVER/loras?name=$lora_name" 2>&1) ;;
    *)
      kind=picture
      body=$(printf 'header = "Authorization: Bearer %s"\n' "$TURBO_MCP_TOKEN" |
             curl -sS --max-time 120 -K - -w '\n%{http_code}' --data-binary @"$file" \
                  -H "Content-Type: application/octet-stream" "$SERVER/upload" 2>&1) ;;
  esac
  code=$(printf '%s' "$body" | tail -n 1)
  json=$(printf '%s' "$body" | sed '$d')
  # A string or number field of the server's one-line JSON answer.
  field() { printf '%s' "$json" | sed -n -e "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p" -e "t" -e "s/.*\"$1\": *\([0-9]*\).*/\1/p"; }
  case "$code" in
    200)
      if [ "$kind" = lora ]; then
        echo "lora $(field name) ($(field trained_for), $(field size_mb) MB) $file"
      else
        echo "$(field url) $(field width)x$(field height) $file"
      fi ;;
    401)
      echo "upload.sh: the server refused the token (put it in $TOKEN_FILE, or ask the user)" >&2
      exit 1 ;;
    000|"")
      echo "upload.sh: cannot reach $SERVER: $json" >&2
      exit 1 ;;
    *)
      echo "upload.sh: $file: $(field error) (HTTP $code)" >&2
      status=1 ;;
  esac
done
exit $status
