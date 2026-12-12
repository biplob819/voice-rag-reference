# Pre-work: before the workshop

Do this before the session, so the hour goes on the exercises and not on installs. No GPU is needed.

1. **Install Docker with Compose v2.** Docker Desktop works on macOS, Windows and Linux. On macOS, colima works as well. On Linux, Docker Engine with the compose plugin also works. Check with `docker compose version`.
2. **Get the repository:**

   ```
   git clone https://github.com/biplob819/voice-rag-reference
   cd voice-rag-reference
   cp .env.example .env
   ```

3. **Build the laptop profile once.** This downloads the Python base image, so do it on a good connection:

   ```
   docker compose --profile laptop build
   ```

4. **Check that it starts:** run `docker compose --profile laptop up`, open http://127.0.0.1:8765/, type "What port range does a NodePort Service use?", and see an answer marked simulated. Stop with Ctrl-C.

If any step fails, bring the error message to the session. The [deployment guide](../deployment-guide.md) has more detail.
