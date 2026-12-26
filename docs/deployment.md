# Deployment guide

There are two ways to host this project:

- **Vercel** hosts the site and a simulated API. This is the current setup.
- **A container** serves the site and the full API on one port, and can make live model calls.

The container has not been deployed anywhere, and it has not been run yet. See [What was tested](#what-was-tested).

## Before you add a key

- **The API has no login and no rate limit.** If `GROQ_API_KEY` is set, anyone with the URL can spend your quota.
- **`/api/logs` is public.** It shows recorded queries to anyone who opens it.
- **CORS allows every site by default.** Set `RAG_ROUTER_CORS_ORIGINS` to the sites you trust. This only limits other websites in a browser; it does not stop scripts or direct requests.
- **Without a key, answers are simulated** (dry run) and no model is called. This is the safest choice for a public demo.

If you need a key on a public server, put a login or a rate-limiting proxy in front of it. Pass keys as environment variables at run time. Never put them in the Dockerfile, `pxxl.toml` or git.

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
- The API runs as a function that installs `api/requirements.txt`. LiteLLM is not in that file, so the API can only give simulated answers there.
- The cost log and index are in `/tmp`, which is temporary.

## What was tested

Tested on 26 December 2026, on an Apple silicon Mac (`linux/arm64`):

- Every step in the Dockerfile ran, including the site export, the Python install and the index build. The code has changed since that build.
- scikit-learn 1.10.0 was installed, the version the trained routers need.
- The image is set to run as the non-root user `app`, and no key is set in its environment.

**The build did not finish cleanly.** The computer ran out of disk space while Docker was unpacking the image, so no container has started.

Not tested:

- The pages, API and health check in a running container
- Changing `PORT`, writing the cost log, and mounting a volume
- Memory use
- Whether the benchmark results appear on the site inside the image
- Searching the image's files for `.env` files (`.dockerignore` excludes them)
- `fastembed` or live model calls in the container
- A `linux/amd64` build
- Any deployment to Pxxl or another container host
