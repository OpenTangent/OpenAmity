"""Unit tests for `src/core/address_book.py` and `src/engrams/tools/contacts/engram/tool.py`."""

from __future__ import annotations

from types import SimpleNamespace

from core.address_book import AddressBookManager
from engrams.tools.contacts.engram.tool import ContactsTool


def test_address_book_crud_search_and_fuzzy_jid_normalization(tmp_path):
    ab_path = tmp_path / "sub" / "address_book.json"
    mgr = AddressBookManager(filepath=str(ab_path))
    assert ab_path.exists()
    assert mgr.list_all() == []

    # Add + duplicate prevention + whitespace stripping
    ok, msg = mgr.add_contact("+27 82 123 4567", "Andrew Smith", relationship="Creator", custom_fields={"email": "andrew@openamity.org", "role": "Founder"})
    assert ok is True and "added successfully" in msg
    ok_dup, msg_dup = mgr.add_contact("+27821234567", "Duplicate")
    assert ok_dup is False and "already exists" in msg_dup

    mgr.add_contact("+OA-ABCD-1234", "Nova", relationship="Peer Agent", custom_fields={"domain": "research"})

    # Fuzzy JID & phone normalization across @c.us, @g.us, @lid, dashes, spaces, leading 0
    for variant in (
        "27821234567@c.us",
        "27821234567@g.us",
        "27821234567@lid",
        "+27-82-123-4567",
        "0821234567",
        "821234567",
    ):
        found = mgr.lookup_by_number(variant)
        assert found is not None, f"Failed fuzzy lookup for {variant!r}"
        assert found["name"] == "Andrew Smith"
    assert mgr.lookup_by_number("+19990000000") is None

    # lookup_by_name (case-insensitive substring)
    assert len(mgr.lookup_by_name("andrew")) == 1
    assert mgr.lookup_by_name("nobody") == []

    # search across name, phone, relationship, custom_fields keys & values
    assert len(mgr.search("smith")) == 1
    assert len(mgr.search("821234")) == 1
    assert len(mgr.search("peer agent")) == 1
    assert len(mgr.search("domain")) == 1  # custom field key
    assert len(mgr.search("openamity.org")) == 1  # custom field value
    assert mgr.search("unmatched_xyz") == []

    # update_contact: name, relationship, add custom key, remove key via None
    ok_u, _ = mgr.update_contact(
        "+27 821234567",
        name="Andrew S.",
        relationship="Partner",
        custom_fields={"role": None, "city": "Cape Town"},
    )
    assert ok_u is True
    updated = mgr.lookup_by_number("+27821234567")
    assert updated["name"] == "Andrew S."
    assert updated["relationship"] == "Partner"
    assert "role" not in updated["custom_fields"]
    assert updated["custom_fields"]["city"] == "Cape Town"

    ok_u_miss, msg_u_miss = mgr.update_contact("+9999", name="Ghost")
    assert ok_u_miss is False and "not found" in msg_u_miss

    # delete_contact
    ok_d, msg_d = mgr.delete_contact("+OA-ABCD-1234")
    assert ok_d is True and "deleted" in msg_d
    ok_d_miss, _ = mgr.delete_contact("+OA-ABCD-1234")
    assert ok_d_miss is False
    assert len(mgr.list_all()) == 1

    # Corrupt JSON recovery returns empty list without crashing
    ab_path.write_text("{corrupt json", encoding="utf-8")
    assert mgr.list_all() == []


def test_contacts_tool_all_commands_and_declarations(isolated_agent_env):
    orch = SimpleNamespace(agent_id=isolated_agent_env["agent_id"])
    tool = ContactsTool(orch)

    decls = {d["name"] for d in tool.get_tool_declarations()}
    assert decls == {f"Contacts_{c}" for c in ContactsTool.commands}

    # Empty list
    assert "empty" in tool.execute("list_contacts").lower()

    # add_contact validation + success
    assert "Error" in tool.execute("add_contact", phone_number="+15551234")
    res_add = tool.execute(
        "add_contact",
        phone_number="+1 555 1234",
        name="Maya Lin",
        relationship="Colleague",
        custom_fields={"email": "maya@example.com"},
    )
    assert "added successfully" in res_add

    # list_contacts populated
    listed = tool.execute("list_contacts")
    assert "Maya Lin" in listed and "maya@example.com" in listed

    # lookup_contact: phone_number (including @c.us JID), search_query, name, misses, missing args
    assert "Found: Maya Lin" in tool.execute("lookup_contact", phone_number="15551234@c.us")
    assert "No contact found" in tool.execute("lookup_contact", phone_number="+999999")
    assert "Found matches for search query" in tool.execute("lookup_contact", search_query="maya@example.com")
    assert "No contact found for query" in tool.execute("lookup_contact", search_query="zzz")
    assert "Found matches" in tool.execute("lookup_contact", name="Maya")
    assert "No contact found for name" in tool.execute("lookup_contact", name="Nobody")
    assert "Error" in tool.execute("lookup_contact")

    # update_contact validation + success
    assert "Error" in tool.execute("update_contact", name="Missing phone")
    assert "updated" in tool.execute(
        "update_contact",
        phone_number="+15551234",
        relationship="Mentor",
        custom_fields={"org": "OpenAmity"},
    )
    assert "Mentor" in tool.execute("lookup_contact", name="Maya")

    # delete_contact validation + success
    assert "Error" in tool.execute("delete_contact")
    assert "deleted" in tool.execute("delete_contact", phone_number="+15551234")
    assert "empty" in tool.execute("list_contacts").lower()

    # Unknown command
    assert "Unknown command" in tool.execute("nope")
