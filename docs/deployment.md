# Deployment guide

There are two ways to host this project:

- **Vercel** hosts the site and the API. Answers are simulated until you add a Groq key. This is the current setup.
- **A container** serves the site and the full API on one port, and can make live model calls.

The container runs in CI with simulated answers, but it has not been deployed anywhere. See [What was tested](#what-was-tested).

## Before you add a key

- **The API has no login.** If `GROQ_API_KEY` is set, anyone with the URL can spend your quota.
- **Live-call limits are off by default.** Only the Vercel setup turns them on. See [Turn on live answers on Vercel](#turn-on-live-answers-on-vercel).
- **`/api/logs` is public by default.** It shows recorded queries to anyone who opens it. Set `EXPOSE_LOGS=false` to hide it, as Vercel does.
- **CORS allows every site by default.** Set `RAG_ROUTER_CORS_ORIGINS` to the sites you trust. This only limits other websites in a browser; it does not stop scripts or direct requests.
- **Without a key, answers are simulated** (dry run) and no model is called. This is the safest choice for a public demo.

If you need a key on a public server, put a login or a rate-limiting proxy in front of it. Pass keys as environment variables at run time. Never put them in the Dockerfile, `pxxl.toml` or git.

## Turn on live answers on Vercel

1. Create a separate key for the site in the [Groq console](https://console.groq.com/keys), so you can revoke it without affecting your own work. Use an account on the free plan if you want no risk of a bill.
2. In the Vercel project, open **Settings > Environment Variables**. Add `GROQ_API_KEY` for **Production** only and mark it sensitive.
3. Redeploy. `/api/health` should then show `"live_capable": true`.

To go back to simulated answers, delete the variable and redeploy.

[api/index.py](../api/index.py) allows 20 live model calls per visitor and 60 in total per hour. A comparison or a cascade counts as three. Set `LIVE_CALLS_PER_VISITOR_PER_HOUR` or `LIVE_CALLS_PER_HOUR` in Vercel to change them.

**These limits are not a hard ceiling.** Each running copy of the function counts separately and starts from zero after a restart. Groq's own quota is the real cap. For a stronger limit, add a rate-limit rule for `/api/` in Vercel's Firewall settings.

## Run it locally with Docker

Building needs a few GB of free disk space.

```bash
docker build -t rag-router .
docker run --rm -p 8000:8000 rag-router
```

Open http://localhost:8000. In another terminal, check the API:

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the Pro plan rate limit?", "dry_run": true}'
```

For live answers, export `GROQ_API_KEY` in your shell, then pass it by name. Publishing on `127.0.0.1` keeps the port private to your computer:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e GROQ_API_KEY rag-router
```

To use another port, set `PORT`:

```bash
docker run --rm -p 9000:9000 -e PORT=9000 rag-router
```

The cost log is lost when the container is replaced. To keep it, mount a volume:

```bash
docker run --rm -p 8000:8000 -v rag-router-logs:/app/logs rag-router
```

The container runs as user ID 10001, which must be able to write to the mounted folder.

## Environment variables

All are optional.

| Variable | Image default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `8000` | Port the server listens on |
| `GROQ_API_KEY` | none | Turns on live calls. Secret |
| `OPENROUTER_API_KEY` | none | Needed only if a tier uses an `openrouter/` model. Secret |
| `RAG_ROUTER_CORS_ORIGINS` | all sites | Allowed origins, separated by commas |
| `LIVE_CALLS_PER_VISITOR_PER_HOUR` | `0` (no limit) | Live model calls one visitor can make per hour. Behind a proxy, it must overwrite `X-Forwarded-For` |
| `LIVE_CALLS_PER_HOUR` | `0` (no limit) | Live model calls per hour for everyone together |
| `EXPOSE_LOGS` | `true` | Whether `/api/logs` can be read |
| `EMBEDDING_BACKEND` | `tfidf` | `tfidf` or `fastembed` |
| `COST_LOG_PATH` | `/app/logs/cost_log.jsonl` | Cost log file |
| `VECTOR_INDEX_DIR` | `/app/data/index` | Search index, built into the image |
| `CORPUS_PATH` | `/app/data/sample_corpus/corpus.jsonl` | Documents to search |
| `MODELS_DIR` | `/app/data/models` | Trained routers v2 and v3 |
| `RAG_ROUTER_STATIC_DIR` | `/app/web/out` | Exported site |

[.env.example](../.env.example) lists the model and price settings.

The image uses `tfidf` to keep memory use low. `fastembed` is what the trained routers were built on, but it downloads a model and rebuilds the index at startup, so it needs internet access, more memory and a slower start.

## Host it on Pxxl

These steps come from [Pxxl's documentation](https://docs.pxxl.app), read on 26 December 2026. They have not been tried. You need to do them yourself because they use your account.

### Keep `vercel.json` out of the deploy

When `pxxl.toml` has no routing rules, Pxxl [applies the ones in `vercel.json`](https://docs.pxxl.app/deploy/routing). Ours send every `/api/...` request to `/api/index`, which exists only on Vercel, so the API would most likely break. Adding rules to `pxxl.toml` as well makes the deploy fail.

Use one of these:

- **Pxxl CLI:** `.pxxlignore` leaves `vercel.json` out of the upload. The CLI [resets `.pxxlignore`](https://docs.pxxl.app/get-started/cli) on `init`, `link`, `unlink` and after each deploy, so restore it with `git checkout .pxxlignore` before the next one.
- **GitHub:** deploy a separate branch with `vercel.json` removed. `.pxxlignore` is documented only for CLI uploads. Don't remove the file from `main`, because Vercel needs it.

### Steps

1. Create a Pxxl account and install the CLI as described in its [CLI guide](https://docs.pxxl.app/cli/overview), or connect the GitHub repository.
2. Deploy the repository root. Pxxl [builds the `Dockerfile`](https://docs.pxxl.app/deploy/builds#dockerfile-builds) it finds there. With the CLI, the first deploy is `pxxl deploy --name <name>`.
3. Set the project's **Port** to `8000`. Pxxl passes it to the app as `PORT`.
4. Under **Settings > Health check**, turn on the HTTP check with path `/api/health` and status `200`.
5. Add `RAG_ROUTER_CORS_ORIGINS` as an environment variable. Add `GROQ_API_KEY` only after reading [Before you add a key](#before-you-add-a-key).
6. Open `/api/health` and `/numbers` on the live URL, and send one dry-run query.

Pxxl's [Free plan](https://docs.pxxl.app/account/plans) allows 0.5 GB of memory per project and no volumes. We have not measured how much memory the container uses, so check that it fits. On paid plans, mount a [volume](https://docs.pxxl.app/projects/volumes) at `/app/logs` to keep the cost log. Pxxl's docs don't say which user owns a new volume, so check that the log is written.

## Other container hosts

Any host that builds a Dockerfile should work:

- Send traffic to the port in `PORT`, or to 8000 if it isn't set.
- Use `/api/health` as the health check.
- Set keys as runtime secrets, not build arguments.

## How Vercel differs

- Vercel deploys from `main` using `vercel.json`. It doesn't use the Dockerfile.
- The API runs as a function that installs `api/requirements.txt`. LiteLLM is too large for it, so the API calls Groq directly. Models on other hosts do not work there.
- The cost log and index are in `/tmp`, which is temporary.

## What was tested

The [CI workflow](../.github/workflows/ci.yml) runs on every pull request and every push to `main`. Its container job uses `linux/amd64`, has no API key, and checks that:

- The image builds from the `Dockerfile` and the container starts.
- `/api/health` reports `ok`, a loaded search index and no live-call support.
- `/numbers` loads and includes the benchmark results.
- One dry-run `POST /api/query` returns a simulated answer.

An earlier build on an Apple silicon Mac (`linux/arm64`) ran every step in the Dockerfile, but the computer ran out of disk space while unpacking the image. No container has been started on `linux/arm64`.

Not tested:

- The other pages and API endpoints in a running container
- Docker's own `HEALTHCHECK`
- Changing `PORT`, reading back the cost log, and mounting a volume
- Memory use
- Searching the image's files for `.env` files (`.dockerignore` excludes them)
- `fastembed` or live model calls in the container
- Any deployment to Pxxl or another container host
