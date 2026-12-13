"""Turns of served agents, for protocols whose requests come and go.

Shared by the HTTP servers whose clients continue a conversation with a new request: the
OpenAI-compatible server (``previous_response_id``) and the AG-UI server (threads).

- ``conversations``: which session a request's turn runs in
- ``live_turns``: turns that wait for the client and go on with its next request
- ``client_tools``: tools the client runs
"""
