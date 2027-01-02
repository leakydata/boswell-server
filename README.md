# Boswell Server

The home processing server for [Boswell Phone](https://github.com/leakydata/boswell-phone):
your own computer (with an NVIDIA GPU) does the heavy lifting — speech detection,
transcription, speaker separation, voiceprints and sound tagging — with models far larger
than a phone can run, and sends finished transcripts back to the phone.

**Status: the server works; the phone side is being built.** On an RTX 4090 a 30-second
recording takes under a second end to end:


| Step | Model | Time |
|---|---|---|
| Who spoke when | pyannote speaker-diarization **community-1** (GPU) | ~0.2 s |
| Words | NVIDIA **Parakeet TDT 0.6B v3**, full precision (GPU, onnx-asr) | ~0.17 s |
| Voiceprints | the phone's own models: WeSpeaker ResNet34-LM or **ReDimNet2-B6** (GPU) | < 0.2 s |
| Sounds | CED-Mini (GPU) | ~0.18 s |

## Why these models

Each was chosen by measuring the candidates on the owner's own Omi recordings
(scripts in `tools/`), not by leaderboard:

| Job | Kept | Measured against | Result |
|---|---|---|---|
| Words | Parakeet TDT 0.6B v3 | Parakeet v2, Canary 1B v2, Whisper large-v3, the phone's Nemotron | 12.5% words wrong on the owner's corrected lines, vs 15.0–19.4% (`asr_lines.py`) |
| Who spoke when | community-1 | pyannote 3.1 | 31.1% vs 36.1% diarization error, right speaker count 53/80 vs 38/80, on conversations stitched from named speakers (`diar_bench.py`) |
| Voiceprints | ReDimNet2-B6 | WeSpeaker ResNet34-LM, w2v-BERT 2.0 | right person for 92.3% of hand-named voices vs 82.1% and 76.9% (`voice_bench.py`) |
| Speech or not | pyannote segmentation | Silero VAD v5 | 385/400 recordings right vs 358/400, 37 vs 484 ms (`vad_bench.py`) |

Published scores didn't always carry over: w2v-BERT 2.0 has the best published
speaker-verification result (VoxCeleb1-O 0.14%), and was the weakest of the three
on the owner's recordings.

## Running it

```bash
uv sync                          # Linux with an NVIDIA GPU (CUDA 12)
uv run boswell-server fetch-models
uv run boswell-server doctor     # what's in place
uv run boswell-server            # the terminal screen: press p to pair a phone
uv run boswell-server serve      # or headless; then `boswell-server pair` for a code
```

The processing dependencies and application run in the image. Persistent state and model caches live in a host directory; the host only needs Podman and networking. The container uses the host network so it can reach services bound to host loopback and so the host's Tailscale Serve can forward to Boswell. Set `BOSWELL_SERVER_URL` to the address the phone should use, since the container doesn't need the host's Tailscale CLI.

```bash
podman build -t localhost/boswell-server:latest -f Containerfile .
mkdir -p ~/.config/containers/systemd ~/.local/share/boswell-server
cp deploy/boswell.env.example ~/.config/boswell-server.env
# Edit BOSWELL_SERVER_URL in ~/.config/boswell-server.env.
cp deploy/boswell.container ~/.config/containers/systemd/boswell.container
systemctl --user daemon-reload
systemctl --user enable --now boswell.service
podman exec -it boswell-server hf auth login
podman exec boswell-server hf download pyannote/speaker-diarization-community-1
podman exec boswell-server boswell-server fetch-models  # add --skip-asr only with remote STT configured
systemctl --user restart boswell.service
```

The Quadlet runs rootless and stores data under `~/.local/share/boswell-server`. GPU access is optional and off by default, so the container runs on CPU unless you pass a device. With the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html) CDI specs installed, uncomment `AddDevice=nvidia.com/gpu=all` in `deploy/boswell.container` (or pass `--device nvidia.com/gpu=all` to `podman run`) and restart the unit. Set `BOSWELL_STT_URL` and `BOSWELL_STT_MODEL` in the environment file before starting to use remote recognition; `BOSWELL_STT_SEGMENT_FALLBACK=1` enables approximate word timing for segment-only providers. `BOSWELL_ALLOWED_CLIENT_IPS` optionally restricts proxied requests to a comma-separated IP allowlist; the client address is trusted only when the request comes from a proxy listed in `BOSWELL_TRUSTED_PROXY_IPS` (loopback by default). Direct loopback callers without a forwarded header stay allowed so the terminal status screen and local `curl` keep working. The container can call a host-local endpoint through its shared host network. `BOSWELL_SERVER_URL` can also be set for the non-container service.

### In the background

```bash
uv run boswell-server install-service     # a systemd user service: starts now, and at every boot
uv run boswell-server uninstall-service   # stops it and removes it
```

`install-service` writes `~/.config/systemd/user/boswell-server.service` (this checkout's
`.venv/bin/boswell-server serve`), enables and starts it, and turns on lingering
(`loginctl enable-linger`) so it runs from boot without anyone logging in. `BOSWELL_PORT`,
`BOSWELL_SERVER_URL`, `BOSWELL_SERVER_DATA` and `BOSWELL_SERVER_MODELS`, if set, go into the unit. If the port is
already taken (say, by a server in a terminal), it's enabled but not started: stop the other one,
then `systemctl --user start boswell-server`. Its log: `journalctl --user -u boswell-server -f`.
`doctor` says whether it's installed and running.

### The screen

`boswell-server` with nothing running loads the models and runs the server itself; quitting
stops it. With the service (or another server) already on the port, it **attaches** instead: it
loads nothing and shows the running server's models, GPU, recordings and log (from
`GET /v1/local/status`, answered only to this computer, never through a proxy). Pairing (`p`)
and forgetting a phone (`f`) work the same way; `c` clears the recordings list and the log on
this screen only; `q` closes the screen and leaves the server running.

pyannote's diarization model is gated on Hugging Face: accept its terms and run
`huggingface-cli login` once. [Tailscale](https://tailscale.com) on this computer and the
phone lets the phone reach it from anywhere.

### Optional: smaller GPUs

If you run out of GPU memory, try `BOSWELL_LOW_VRAM=1 uv run boswell-server serve`
(`true` or `yes` also enable it). For an installed service, set `BOSWELL_LOW_VRAM=1`
in its environment and restart it. This sets pyannote's segmentation and embedding
batches to 2, disables NeMo decoder CUDA graphs, and keeps warm-up and clip analysis
from loading models at the same time. Clips may take longer, especially during
startup. Unset the variable or set it to `0` and restart to restore the defaults.
No model changes or phone re-pairing are needed.

### Optional remote speech recognition

Set `BOSWELL_STT_URL` to use an OpenAI-compatible `/v1/audio/transcriptions` endpoint instead of loading Boswell's local NeMo ASR model. `BOSWELL_STT_MODEL` selects the model (default: `parakeet-tdt-v3:0.6b`). By default, the provider must return word-level timestamps in `verbose_json`; responses without them are rejected. For providers that return only segment timestamps, set `BOSWELL_STT_SEGMENT_FALLBACK=1` to estimate word boundaries in proportion to each word's character count. These estimates are approximate, not forced alignment, and Boswell marks them in the engine description. The rest of the pipeline stays on this computer.

For a local OpenAI-compatible speech-recognition endpoint, adjust the URL and model name for your provider:

```bash
export BOSWELL_STT_URL=http://127.0.0.1:8000/v1/audio/transcriptions
export BOSWELL_STT_MODEL=your-model
export BOSWELL_STT_SEGMENT_FALLBACK=1
```

Set these before `install-service` so systemd receives them; rerun `install-service` to update an existing unit. With `BOSWELL_STT_URL` unset, existing local transcription is unchanged. A configured endpoint receives Omi audio, so use only a provider you trust; loopback keeps this example on the same computer.

### HTTPS

```bash
sudo tailscale serve --bg --https=443 http://127.0.0.1:8765
```

With HTTPS certificates turned on for the tailnet (admin console → DNS), Tailscale passes the
server on at `https://<this computer>.<tailnet>.ts.net` with a real certificate. The server
notices, and its pairing code gives the phone that address; a phone paired over plain HTTP
moves to it by itself.

### AI on this computer

The phone's assistant (questions, titles and summaries, briefs, the listening watcher) can use the Home server instead of OpenRouter: Device → Assistant → Where the AI runs → Home server. By default, the server sends requests to local [Ollama](https://ollama.com), using the same OpenAI-style chat-completions format the phone already speaks. The web console can also select any provider that implements OpenAI-compatible `/v1/chat/completions`; its existing Home server selection does not change.

For Ollama, the console can list models already installed on that server. For an OpenAI-compatible provider, enter its API base URL (for example, `https://provider.example/v1`) and optional API key, then **Load model IDs** before saving; this queries the draft provider settings without changing the saved configuration. If a provider does not expose `/models`, enter its exact model ID manually. No model is downloaded by the console. The provider must support the chat-completions and tool-call format used by the phone.

The API key is stored in the owner's server-data settings file with owner-only permissions. It is not sent back to the browser or written to logs. An empty key input keeps the existing key only when the provider and base URL are unchanged; changing provider/URL clears the old key unless a new one is entered. Use HTTPS for non-loopback provider URLs; plain HTTP is allowed only for loopback. By default, remote providers must resolve only to globally routable addresses. To use a self-hosted provider on a private network, set `BOSWELL_LLM_ALLOWED_PRIVATE_HOSTS` to a comma-separated list of exact trusted hostnames or IPs in the server environment; the server pins each request to the resolved address to prevent DNS rebinding. Keep that allowlist narrow. A remote provider receives the phone's assistant prompts, conversation context, and tool definitions, so that data leaves the server. Web searches still use OpenRouter's own integration.

The default remains local Ollama (`gemma4:e4b`). `BOSWELL_LLM_MODEL` remains an environment-controlled Ollama model and makes the console read-only. If it is unset, the console's provider choice applies immediately to new chat requests. Tool-call support, output quality, memory use, speed and provider costs vary.

For a foreground server, set the model on the command:

```bash
BOSWELL_LLM_MODEL='your-installed-ollama-model' uv run boswell-server serve
```

For the native systemd user service, use the same prefix with `install-service` instead of `serve`:

```bash
BOSWELL_LLM_MODEL='your-installed-ollama-model' uv run boswell-server install-service
```

If that service was already running, restart it to apply the new setting:

```bash
systemctl --user restart boswell-server.service
```

For the container deployment, put `BOSWELL_LLM_MODEL=your-installed-ollama-model` in `~/.config/boswell-server.env` and restart `boswell.service`. Leave the variable unset to keep the default or permit console-managed provider settings.

## Web console

The private operator console is served at `/admin`; local access is `http://127.0.0.1:8765/admin`. It shows server readiness, GPU status, Home AI status, the 20 newest in-memory analysis records, and the 30 newest event lines. It refreshes every five seconds. Device and recording labels may appear in those records, so treat every remote console route as administrative access.

The console changes only the server-side Home AI provider. Ollama model IDs come from its installed-model catalog; OpenAI-compatible providers can supply IDs through `/models`, with manual entry available when that endpoint is unsupported. The API key is optional, stored only in `BOSWELL_SERVER_DATA/webui-settings.json` with owner-only permissions, and never returned to the browser. A non-empty `BOSWELL_LLM_MODEL` environment value remains authoritative for Ollama and makes the console read-only. “Use deployment default” clears the console-managed provider and key.

### Tailscale access

You can add `/admin` to an existing Tailscale Serve HTTPS entry point. First inspect `tailscale serve status --json`; preserve the current connector and all other handlers. Do not enable Tailscale Funnel. Set `BOSWELL_ADMIN_TAILSCALE_USERS` to a comma-separated list of exact Tailscale login identities allowed to use the console. An empty or unset value disables tailnet console access. Requests are accepted only when the app sees the local Serve proxy and an allowlisted `Tailscale-User-Login` identity.

After confirming the installed Tailscale CLI supports adding this path without replacing the existing Serve configuration, adapt this template using the existing HTTPS listener port and Boswell port:

```bash
tailscale serve --https="$SERVE_HTTPS_PORT" --set-path=/admin "http://127.0.0.1:${BOSWELL_PORT:-8765}"
```

Then inspect `tailscale serve status --json` again and verify both the connector and `/admin` handlers remain present. Check the page as an allowlisted user and confirm an unallowlisted user receives HTTP 403. The existing optional `BOSWELL_ALLOWED_CLIENT_IPS` filter still applies to proxied requests.

### Optional LAN access

LAN console access is off unless `BOSWELL_ADMIN_LAN_CIDRS` contains one or more client CIDRs. Use an operator-managed LAN-facing **HTTPS reverse proxy** that forwards only `/admin` to the server’s existing loopback listener, overwrites `X-Forwarded-For` with exactly one client IP, sets `X-Forwarded-Proto: https`, preserves the browser’s `Host` header, and **strips all incoming `Tailscale-User-*` headers**. This last step prevents a LAN client from impersonating an allowlisted Tailscale user when the proxy connects over loopback. Add only the proxy’s immediate peer IP to `BOSWELL_TRUSTED_PROXY_IPS`; allow only intended client addresses in `BOSWELL_ADMIN_LAN_CIDRS` (prefer a single-client `/32` or `/128`). The app rejects requests unless the proxy, HTTPS, and client-CIDR checks all pass. The existing optional `BOSWELL_ALLOWED_CLIENT_IPS` filter may further restrict these clients.

Do not expose the backend directly on the LAN, add a firewall rule, or enable LAN access without that trusted HTTPS proxy. If no suitable proxy is already configured, leave `BOSWELL_ADMIN_LAN_CIDRS` empty; LAN access stays disabled. For a native systemd service, set the two admin variables in the environment before running `install-service` (rerun it to update an existing unit). For the container, set them in the environment file and restart the service.

### Spotting TV, video and radio

The phone can ask here whether a voice nobody has named is someone in the room or a device
(a TV, YouTube, the radio): it sends the voice's lines with the conversation around them, and
the server asks [TypeSafe](https://typesafe.ai)'s Jev (`POST /v1/media/judge`). This one does
leave the house: those lines go to TypeSafe. Voices it's sure about (80% or more) the phone marks
as TV, video or radio; from 50% it suggests it on the voice. Device → Home server → "Spot TV,
video and radio" turns it off.

Measured on 208 voices from a real archive: every voice it put at 50% or more was a device (67
of 67), and it found about 60% of them; the rest, mostly hosts chatting casually, it calls live
with confidence. It can't tell a TV from YouTube or the radio. A check costs about $0.00007.

It needs a TypeSafe key, kept in `~/.local/share/boswell-server/typesafe.key` (only you can read it):

```sh
boswell-server typesafe-key            # type it in (not shown)
boswell-server typesafe-key from-env   # or take TYPESAFE_API_KEY from this shell
systemctl --user restart boswell-server
```

`BOSWELL_JEV_MODEL` picks the model (default `jev-latest`).

## The API

| | |
|---|---|
| `GET /v1/health` | is it up, which models |
| `POST /v1/pair` `{code, device}` | a pairing code → this phone's key (stored here only as a hash) |
| `POST /v1/analyze?voice_model=…` | one recording (Ogg Opus or WAV) → words, speakers with turns and voiceprints, sounds |
| `POST /v1/chat/completions` | the assistant's AI, answered by Ollama here (OpenAI format, with tools) |
| `GET /v1/llm` | is the local AI available, which model |
| `POST /v1/media/judge` `{items}` | voices (each: its lines by letter, which letter it is, the sounds heard) → how likely each is a TV, video or radio (TypeSafe's Jev) |
| `GET /v1/media` | can it answer (a TypeSafe key is set) |
| `POST /v1/backup/start` `{files}` | the phone's daily backup, incremental: its whole file list (path, size, sha256) → the files this server doesn't have yet |
| `POST /v1/backup/blobs` | those files, streamed (each: 8-byte length, the bytes, their sha256); each is checked before it's kept |
| `POST /v1/backup/finish` `{session}` | the backup's manifest, written once every file it lists is here |
| `POST /v1/backup` | a whole backup zip, streamed to disk, from a phone too old for the above |
| `GET /v1/backups`, `GET /v1/backups/{name}` | this phone's backups, and one of them as a backup zip to restore from (put together as it's sent); a phone sees only its own |

Backups live in `~/.local/share/boswell-server/backups/<phone>/`: each file once in `files/<sha256>`,
and a small manifest per backup listing its files. The newest 7 backups per phone are kept, and a
file no kept backup lists is deleted. A day's backup sends only what changed: with real data, about
130 MB of new recordings and rewritten transcripts instead of a 550 MB zip.
| `GET /v1/local/status` | this computer only: what the screen shows (models, GPU, recent recordings, log) |

The phone assembles its transcript from these exactly as it does from its own models, and
matches the voiceprints against its own people.

## The connector (an AI assistant reads your lifelog)

A separate [MCP](https://modelcontextprotocol.io) server with **read-only tools** that lets an AI assistant in
the cloud, such as Meta's Muse, read what Boswell has recorded. Backups are mounted read-only; a separate
writable directory holds the connector's index, OAuth state, and audit log. Muse runs in Meta's cloud, so with the
connector on, your transcripts leave the house for Meta every time Muse asks for them. It runs as its
own process on `127.0.0.1:8770`, apart from the phone's server, and is public only while Tailscale
Funnel passes it on.

**What it gives the assistant.** The data comes from the phone's newest daily backup here (never the
backup itself; the connector builds its own index, `~/.local/share/boswell-server/connector/index.db`,
and builds it again within 10 minutes of a newer backup arriving):

| Tool | |
|---|---|
| `search_conversations(query, person?, start_date?, end_date?)` | full-text search over everything said: lines with conversation id, time and speaker, plus matching titles and summaries |
| `get_day(date)` | a day's conversations: time span, people, title, summary, first words |
| `get_conversation(conversation_id, offset, limit)` | a whole transcript, every line with its time and speaker, a page at a time |
| `recent_conversations(days)` | the latest conversations |
| `list_people()`, `get_person(name_or_id)` | who's named; one person's conversations, how often you talk, life facts about them |
| `list_todos(include_done)` | the to-do list |
| `list_memories(person?, query?)`, `assistant_history()` | the assistant's life facts and logs; questions asked to Boswell and its answers |
| `stats(start_date?, end_date?)` | talk time per person, conversations per day |

Conversations are grouped and speakers named as the phone does: a new conversation after 60 seconds
without speech; named people by name, "Unknown voice #N" for a recurring voice nobody named,
"TV / media" for a TV voice, "Boswell" for the assistant's own spoken answers. Audio is never served,
and there's nothing else: any other path is a 404.

**Who can read.** Every request needs a token. An assistant gets one by OAuth 2.1 with PKCE, as the
MCP authorization spec describes (`/.well-known/oauth-protected-resource`,
`/.well-known/oauth-authorization-server`, dynamic client registration). Muse can also use the client
id `muse`, known in advance. Approving a connection takes the **approval passphrase**, typed on the
connector's own page. Access tokens last an hour, and refresh tokens 30 days, replaced on each use.
Tokens are stored only as hashes. A client that can only send a fixed header can use the **static
token** instead. Five wrong passphrases from one address lock it out for 15 minutes, and ten from
anywhere in an hour lock out everyone until the hour is up. Requests are rate-limited and kept small.
Every tool call is written to an audit log: when, from where, which tool and arguments, and how much
came back.

**Connecting Hermes Agent.** Hermes uses the client-ID metadata document at
`https://hermesagent.com/oauth/client-metadata.json`. The connector allows that exact HTTPS host in
its client-metadata host allowlist, fetches the document without following redirects, and verifies
that its `client_id` matches the requested identifier. Keep this allowlist explicit; do not fetch
arbitrary client-provided metadata URLs.

Add the connector in Hermes using its URL as reachable from the Hermes runtime:

```bash
hermes mcp add boswell --url https://<connector-host>/mcp --auth oauth
```

Approve the request on Boswell's approval page with the local passphrase. For headless or
containerized Hermes clients, the browser must be able to reach the authorization endpoint and the
OAuth loopback callback must return to Hermes. If a secure SSH tunnel is used, constrain forwarding
to the required loopback destinations instead of exposing the connector or callback publicly.

```bash
uv run boswell-server connector install-service    # systemd user service boswell-connector, on 127.0.0.1:8770
uv run boswell-server connector status             # the index, the service, tokens
uv run boswell-server connector passphrase         # the approval passphrase (made on first use)
uv run boswell-server connector rotate-passphrase  # a new one; also clears lockouts
uv run boswell-server connector token              # the static bearer token
uv run boswell-server connector revoke             # every token revoked and a new static token: approve again
uv run boswell-server connector audit -n 50        # the last 50 calls and approvals
uv run boswell-server connector reindex            # build the index now
```

(`uv run boswell-connector …` does the same.) Secrets live in `~/.local/share/boswell-server/connector/`
with mode 600, and are never logged. Logs: `journalctl --user -u boswell-connector -f`.

**Turning it on and off.** Funnel, allowed for this computer on ports 443, 8443 and 10000, puts only
the connector on the internet, at `https://<this computer>.<your tailnet>.ts.net:8443`:

```bash
sudo tailscale funnel --bg --https=8443 http://127.0.0.1:8770    # on
sudo tailscale funnel --https=8443 off                           # off
tailscale funnel status
```

The phone's server stays tailnet-only on 443. The address comes from this computer's Tailscale name; to use another, set
`BOSWELL_CONNECTOR_URL` (it goes into the metadata and tokens) and run `install-service` again.

**Adding it to Muse.** In Muse, add a custom connector with the server URL
`https://<this computer>.<your tailnet>.ts.net:8443/mcp` (`connector status` prints it). If it asks for a client id, use `muse`; leave the secret
empty. Muse sends you to the connector's page: type the passphrase and choose **Allow reading**. Only
do that right after you started connecting yourself: whoever gets the page approved can read
everything. If Muse asks for an API key or header instead, give it `Authorization: Bearer <token>`
with the static token. To cut it off, run `connector revoke`, then turn Funnel off.

## The plan

- **Private by design.** The phone reaches the server over [Tailscale](https://tailscale.com),
  a private network between your own devices; nothing is exposed to the internet (except the
  connector, while Funnel is on). Each phone pairs once by scanning a QR code and authenticates
  every request with its own key.
- **The phone stays in charge.** People, names and voices live on the phone; the server returns
  transcripts in the phone's own format, with voiceprints the phone matches. When home is out
  of reach, the phone does the work itself.
- **A small terminal screen** (built with Textual): GPU, queue, paired phones, models, logs.
- **Models chosen by measurement** on real recordings, using CUDA where possible.

## License

[Apache License 2.0](LICENSE). **Credit is required:** keep the copyright notice and the
[NOTICE](NOTICE) file in anything you distribute.

Copyright 2026 Nathan Jones ([@leakydata](https://github.com/leakydata)).
