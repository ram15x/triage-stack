import asyncio

from mcp import Client

from triage.mcp_server import build_server


def call(name, **args):
    async def go():
        async with Client(build_server()) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            return names, await c.call_tool(name, args)

    return asyncio.run(go())


def test_tools_are_listed_and_classification_works():
    names, res = call("classify_message", message="My card has not arrived yet", top_k=2)
    assert {"classify_message", "search_policy", "create_ticket"} <= names
    assert not res.is_error
    assert "card_arrival" in str(res.content) or "card_delivery" in str(res.content)


def test_search_policy_returns_citable_ids():
    _, res = call("search_policy", question="how long does a new card take to be delivered")
    assert "cards-delivery#" in str(res.content)


def test_create_ticket_returns_an_id():
    _, res = call("create_ticket", message="I never got my refund", intent="Refund_not_showing_up")
    assert "T-0001" in str(res.content)
