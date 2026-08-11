# Security policy

## Current support boundary

Open Voice Agent is pre-alpha software. The browser server is a local
diagnostics transport, binds to `127.0.0.1` by default, and does not provide
authentication, authorization, TLS termination, tenant isolation, or abuse
controls. It is not supported on a public network.

No release line currently receives production security support.

## Reporting a vulnerability

Do not open a public issue containing an exploit, credential, private audio, or
personal transcript. Use GitHub's private vulnerability reporting/security
advisory flow for this repository when available, or contact the repository
owner privately.

Include:

- affected commit or version;
- exact local configuration and transport exposure;
- reproduction steps with synthetic, non-sensitive data;
- expected impact;
- whether credentials, audio, transcripts, or model files could be exposed.

## Data and credential rules

- The default local pipeline does not require cloud speech credentials.
- Provider adapters must obtain secrets from runtime configuration and must not
  log, persist, or return them in events.
- Tests and fixtures must not contain personal recordings or production data.
- Debug logs and benchmark reports should omit raw audio/transcript content by
  default or use explicit redaction.
- Downloaded models must pass the repository's checksum verification before use.

## Before any remote deployment

A deployment outside loopback requires, at minimum:

- authenticated and authorized connection establishment;
- TLS and origin policy appropriate to the client;
- request, connection, audio-size, and rate limits;
- dependency and container scanning;
- secret management and log redaction;
- tenant/session isolation and bounded resource use;
- graceful shutdown, monitoring, incident response, and rollback procedures;
- a privacy policy and retention controls for audio and transcripts.

Passing the repository's local Chromium test does not satisfy these controls.
