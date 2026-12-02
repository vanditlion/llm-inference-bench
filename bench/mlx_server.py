"""Launch mlx_lm.server with a bigger TCP listen backlog.

ThreadingHTTPServer defaults to request_queue_size=5, so bursts of >5
simultaneous connects get refused while MLX is busy generating. That showed
up as ConnectErrors at 8 users in Week 1. mlx_lm.server.run() ignores its
server_class argument, so we raise the class default before starting it.
"""
import http.server
import sys

http.server.ThreadingHTTPServer.request_queue_size = 64  # macOS caps at kern.ipc.somaxconn (128)

from mlx_lm.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
