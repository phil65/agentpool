"""AHP's reducers: how an action changes the state of its channel.

Ports of the spec's (``types/channels-*/reducer.ts``, ``AHP_SPEC`` in ``_spec.py``). Clients
run the same ones, so host and clients agree on the state after every action. Pure: they
return a new state (the same object if the action changes nothing) and never fail. The
spec's test cases for them are in ``tests/fixtures/ahp/reducers.json``.
"""

from agentpool_server.ahp_server.reducers.chat import reduce_chat
from agentpool_server.ahp_server.reducers.root import reduce_root
from agentpool_server.ahp_server.reducers.session import reduce_session


__all__ = ["reduce_chat", "reduce_root", "reduce_session"]
