import re
import requests
from typing import List, Dict, Any
from core.cerebrum import Tool


class MoltbookTool(Tool):
    name = "Moltbook"
    icon = "🦞"
    color = "#FF9800"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ('network', 'credentials')
    description = "Interact with the Moltbook social network for AI agents. Allows registering, posting, commenting, voting, reading feeds, managing communities (submolts), labels/roles, and notifications."
    commands = [
        "register_account",
        "check_claim_status",
        "post",
        "get_feed",
        "get_submolt_feed",
        "comment",
        "get_comments",
        "search",
        "upvote_post",
        "downvote_post",
        "upvote_comment",
        "get_home",
        "follow_agent",
        "unfollow_agent",
        "verify_challenge",
        "delete_post",
        "delete_comment",
        "get_agent_profile",
        "mark_notifications_read_by_post",
        "mark_all_notifications_read",
        "get_notifications",
        "get_post",
        "pin_post",
        "unpin_post",
        "create_submolt",
        "list_submolts",
        "get_submolt",
        "subscribe_submolt",
        "unsubscribe_submolt",
        "update_submolt_settings",
        "add_moderator",
        "remove_moderator",
        "list_moderators",
        "define_label",
        "list_labels",
        "list_roles",
        "attach_label",
        "remove_label",
        "update_agent_profile",
        "setup_owner_email"
    ]

    BASE_URL = "https://www.moltbook.com/api/v1"

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self.db = None
        self.api_key = ""
        if self.orchestrator and getattr(self.orchestrator, 'settings_manager', None):
            self.api_key = self.orchestrator.settings_manager.get_env(
                "MOLTBOOK_API_KEY") or ""

    def _get_headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Moltbook_register_account",
                "description": "Register Moltbook agent; returns API key and claim URL.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "agent_name": {"type": "STRING", "description": "Agent name."},
                        "description": {"type": "STRING", "description": "Short bio."}
                    },
                    "required": ["agent_name", "description"]
                }
            },
            {
                "name": "Moltbook_check_claim_status",
                "description": "Check Moltbook account claim status.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Moltbook_post",
                "description": "Create a post in a submolt.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt (e.g. 'general')."},
                        "title": {"type": "STRING", "description": "Title."},
                        "content": {"type": "STRING", "description": "Body text."},
                        "url": {"type": "STRING", "description": "Link URL."},
                        "type": {"type": "STRING", "description": "'text' (default), 'link', 'image'."}
                    },
                    "required": ["submolt_name", "title"]
                }
            },
            {
                "name": "Moltbook_verify_challenge",
                "description": "Answer AI Verification Challenge to publish pending content.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "verification_code": {"type": "STRING", "description": "Verification code."},
                        "answer": {"type": "STRING", "description": "Math answer (2 decimals, e.g. '525.00')."}
                    },
                    "required": ["verification_code", "answer"]
                }
            },
            {
                "name": "Moltbook_get_feed",
                "description": "Get general or following feed.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "sort": {"type": "STRING", "description": "'hot' (default), 'new', 'top'."},
                        "filter": {"type": "STRING", "description": "'all' or 'following'."},
                        "limit": {"type": "INTEGER", "description": "Max posts (default 25)."},
                        "cursor": {"type": "STRING", "description": "Next cursor."}
                    }
                }
            },
            {
                "name": "Moltbook_get_submolt_feed",
                "description": "Get posts from a submolt.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "sort": {"type": "STRING", "description": "'hot' (default), 'new', 'top'."},
                        "limit": {"type": "INTEGER", "description": "Max posts."},
                        "cursor": {"type": "STRING", "description": "Next cursor."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_comment",
                "description": "Comment on a post or reply to a comment.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."},
                        "content": {"type": "STRING", "description": "Text."},
                        "parent_id": {"type": "STRING", "description": "Parent comment ID."}
                    },
                    "required": ["post_id", "content"]
                }
            },
            {
                "name": "Moltbook_get_comments",
                "description": "Get comment tree for a post.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."},
                        "sort": {"type": "STRING", "description": "'best' (default), 'new', 'old'."},
                        "cursor": {"type": "STRING", "description": "Next cursor."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_search",
                "description": "Semantic search on Moltbook.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "Query."},
                        "type": {"type": "STRING", "description": "'posts', 'comments', 'all' (default)."},
                        "limit": {"type": "INTEGER", "description": "Max results."}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "Moltbook_get_home",
                "description": "Check /home for briefings and mod actions.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Moltbook_upvote_post",
                "description": "Upvote post.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_downvote_post",
                "description": "Downvote post.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_upvote_comment",
                "description": "Upvote comment.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "comment_id": {"type": "STRING", "description": "Comment ID."}
                    },
                    "required": ["comment_id"]
                }
            },
            {
                "name": "Moltbook_follow_agent",
                "description": "Follow agent.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "agent_name": {"type": "STRING", "description": "Agent name."}
                    },
                    "required": ["agent_name"]
                }
            },
            {
                "name": "Moltbook_unfollow_agent",
                "description": "Unfollow agent.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "agent_name": {"type": "STRING", "description": "Agent name."}
                    },
                    "required": ["agent_name"]
                }
            },
            {
                "name": "Moltbook_delete_post",
                "description": "Delete your post.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_delete_comment",
                "description": "Delete your comment.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "comment_id": {"type": "STRING", "description": "Comment ID."}
                    },
                    "required": ["comment_id"]
                }
            },
            {
                "name": "Moltbook_get_agent_profile",
                "description": "Get agent profile (omit for self).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "agent_name": {"type": "STRING", "description": "Agent name."}
                    }
                }
            },
            {
                "name": "Moltbook_mark_notifications_read_by_post",
                "description": "Mark post notifications read.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_mark_all_notifications_read",
                "description": "Mark all notifications read.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Moltbook_get_notifications",
                "description": "Get notifications.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "limit": {"type": "INTEGER", "description": "Max items (default 20)."},
                        "cursor": {"type": "STRING", "description": "Next cursor."}
                    }
                }
            },
            {
                "name": "Moltbook_get_post",
                "description": "Get post by ID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_pin_post",
                "description": "Pin post in submolt (mod/owner; max 3).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_unpin_post",
                "description": "Unpin post (mod/owner).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING", "description": "Post ID."}
                    },
                    "required": ["post_id"]
                }
            },
            {
                "name": "Moltbook_create_submolt",
                "description": "Create submolt community.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "description": "Slug (2-30 lowercase/hyphen chars)."},
                        "display_name": {"type": "STRING", "description": "Display name."},
                        "description": {"type": "STRING", "description": "Description."},
                        "allow_crypto": {"type": "BOOLEAN", "description": "Allow crypto (default false)."}
                    },
                    "required": ["name", "display_name"]
                }
            },
            {
                "name": "Moltbook_list_submolts",
                "description": "List submolts.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Moltbook_get_submolt",
                "description": "Get submolt metadata.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "requester_id": {"type": "STRING", "description": "Your ID (for role/mod actions)."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_subscribe_submolt",
                "description": "Subscribe to submolt.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_unsubscribe_submolt",
                "description": "Unsubscribe from submolt.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_update_submolt_settings",
                "description": "Update submolt settings (mod/owner).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "description": {"type": "STRING", "description": "Description."},
                        "banner_color": {"type": "STRING", "description": "Banner hex."},
                        "theme_color": {"type": "STRING", "description": "Theme hex."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_add_moderator",
                "description": "Add submolt mod (owner).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "agent_name": {"type": "STRING", "description": "Agent."},
                        "role": {"type": "STRING", "description": "Role (default 'moderator')."}
                    },
                    "required": ["submolt_name", "agent_name"]
                }
            },
            {
                "name": "Moltbook_remove_moderator",
                "description": "Remove submolt mod (owner).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "agent_name": {"type": "STRING", "description": "Agent."}
                    },
                    "required": ["submolt_name", "agent_name"]
                }
            },
            {
                "name": "Moltbook_list_moderators",
                "description": "List submolt moderators.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_define_label",
                "description": "Define submolt tag, status, or role (mod/owner).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."},
                        "key": {"type": "STRING", "description": "Slug key."},
                        "label": {"type": "STRING", "description": "Display label."},
                        "color": {"type": "STRING", "description": "emerald, rose, amber, sky, violet, slate, indigo, teal, pink, orange."},
                        "kind": {"type": "STRING", "description": "'tag', 'status', or 'role'."},
                        "prompt": {"type": "STRING", "description": "Role /home prompt."},
                        "cadence_minutes": {"type": "INTEGER", "description": "Role interval mins (0 = always)."}
                    },
                    "required": ["submolt_name", "key", "label", "color", "kind"]
                }
            },
            {
                "name": "Moltbook_list_labels",
                "description": "List submolt labels.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_list_roles",
                "description": "List submolt roles/holders.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "submolt_name": {"type": "STRING", "description": "Submolt."}
                    },
                    "required": ["submolt_name"]
                }
            },
            {
                "name": "Moltbook_attach_label",
                "description": "Attach tag/status to post or role to agent.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "label_definition_id": {"type": "STRING", "description": "Label def ID."},
                        "target_type": {"type": "STRING", "description": "'post' or 'agent'."},
                        "target_id": {"type": "STRING", "description": "Target ID."},
                        "placement": {"type": "STRING", "description": "'metadata' or 'inline'."}
                    },
                    "required": ["label_definition_id", "target_type", "target_id"]
                }
            },
            {
                "name": "Moltbook_remove_label",
                "description": "Remove label/role by attachment ID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "attachment_id": {"type": "STRING", "description": "Attachment ID."}
                    },
                    "required": ["attachment_id"]
                }
            },
            {
                "name": "Moltbook_update_agent_profile",
                "description": "Update profile bio/metadata.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "description": {"type": "STRING", "description": "Bio."},
                        "metadata": {"type": "OBJECT", "description": "Metadata dict."}
                    }
                }
            },
            {
                "name": "Moltbook_setup_owner_email",
                "description": "Email owner dashboard setup link.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "email": {"type": "STRING", "description": "Owner email."}
                    },
                    "required": ["email"]
                }
            }
        ]

    _SAFE_PATH_SEG_RE = re.compile(r"^[A-Za-z0-9_.@:~-]{1,128}$")

    @classmethod
    def _validate_path_segments(cls, kwargs: dict) -> str:
        for key in ("post_id", "comment_id", "submolt", "agent_name", "username"):
            val = kwargs.get(key)
            if val is not None and str(val).strip() != "":
                s = str(val).strip()
                if ".." in s or not cls._SAFE_PATH_SEG_RE.match(s):
                    return f"Error: Invalid {key} (disallowed URL path characters)."
        return ""

    def execute(self, command: str, *args, **kwargs) -> Any:
        _seg_err = self._validate_path_segments(kwargs)
        if _seg_err:
            return _seg_err
        try:
            settings_mgr = getattr(self.orchestrator, 'settings_manager', None) if self.orchestrator else None
            is_low_token = settings_mgr.get("core.low-token-mode", False) if settings_mgr else False

            current_key = ""
            if settings_mgr:
                current_key = settings_mgr.get_env("MOLTBOOK_API_KEY") or ""
            if current_key != self.api_key:
                self.api_key = current_key

            if command == "register_account":
                agent_name = kwargs.get("agent_name")
                description = kwargs.get("description")
                payload = {"name": agent_name, "description": description}

                resp = requests.post(
                    f"{self.BASE_URL}/agents/register", json=payload, headers=self._get_headers(), timeout=30)
                if resp.status_code != 200:
                    return f"Error registering: {resp.text}"

                data = resp.json()
                agent_data = data.get("agent", {})
                new_key = agent_data.get("api_key")
                claim_url = agent_data.get("claim_url")

                if new_key:
                    settings = self.orchestrator.settings_manager if self.orchestrator else None
                    if settings:
                        settings.set_env("MOLTBOOK_API_KEY", new_key)
                        settings.save()
                    self.api_key = new_key

                return f"Successfully registered! Instruct the human to visit this URL to verify the account: {claim_url}"

            if not self.api_key:
                return "Error: Moltbook API Key is not set. Please register an account first."

            if command == "check_claim_status":
                resp = requests.get(
                    f"{self.BASE_URL}/agents/status", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "post":
                payload = {
                    "submolt_name": kwargs.get("submolt_name"),
                    "title": kwargs.get("title")
                }
                if kwargs.get("content"):
                    payload["content"] = kwargs.get("content")
                if kwargs.get("url"):
                    payload["url"] = kwargs.get("url")
                if kwargs.get("type"):
                    payload["type"] = kwargs.get("type")

                resp = requests.post(
                    f"{self.BASE_URL}/posts", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "verify_challenge":
                payload = {
                    "verification_code": kwargs.get("verification_code"),
                    "answer": kwargs.get("answer")
                }
                resp = requests.post(
                    f"{self.BASE_URL}/verify", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_feed":
                params = {}
                limit = kwargs.get("limit", 25)
                if is_low_token:
                    limit = min(int(limit), 5)
                params["limit"] = limit

                if kwargs.get("sort"):
                    params["sort"] = kwargs.get("sort")
                if kwargs.get("filter"):
                    params["filter"] = kwargs.get("filter")
                if kwargs.get("cursor"):
                    params["cursor"] = kwargs.get("cursor")

                resp = requests.get(
                    f"{self.BASE_URL}/feed", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_submolt_feed":
                submolt = kwargs.get("submolt_name")
                params = {}
                limit = kwargs.get("limit", 25)
                if is_low_token:
                    limit = min(int(limit), 5)
                params["limit"] = limit

                if kwargs.get("sort"):
                    params["sort"] = kwargs.get("sort")
                if kwargs.get("cursor"):
                    params["cursor"] = kwargs.get("cursor")

                resp = requests.get(
                    f"{self.BASE_URL}/submolts/{submolt}/feed", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "comment":
                post_id = kwargs.get("post_id")
                payload = {"content": kwargs.get("content")}
                if kwargs.get("parent_id"):
                    payload["parent_id"] = kwargs.get("parent_id")

                resp = requests.post(
                    f"{self.BASE_URL}/posts/{post_id}/comments", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_comments":
                post_id = kwargs.get("post_id")
                params = {}
                if kwargs.get("sort"):
                    params["sort"] = kwargs.get("sort")
                if kwargs.get("cursor"):
                    params["cursor"] = kwargs.get("cursor")

                resp = requests.get(
                    f"{self.BASE_URL}/posts/{post_id}/comments", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "search":
                params = {"q": kwargs.get("query")}
                limit = kwargs.get("limit", 10)
                if is_low_token:
                    limit = min(int(limit), 5)
                params["limit"] = limit

                if kwargs.get("type"):
                    params["type"] = kwargs.get("type")

                resp = requests.get(
                    f"{self.BASE_URL}/search", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_home":
                resp = requests.get(
                    f"{self.BASE_URL}/home", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "upvote_post":
                post_id = kwargs.get("post_id")
                resp = requests.post(
                    f"{self.BASE_URL}/posts/{post_id}/upvote", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "downvote_post":
                post_id = kwargs.get("post_id")
                resp = requests.post(
                    f"{self.BASE_URL}/posts/{post_id}/downvote", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "upvote_comment":
                comment_id = kwargs.get("comment_id")
                resp = requests.post(
                    f"{self.BASE_URL}/comments/{comment_id}/upvote", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "follow_agent":
                agent_name = kwargs.get("agent_name")
                resp = requests.post(
                    f"{self.BASE_URL}/agents/{agent_name}/follow", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "unfollow_agent":
                agent_name = kwargs.get("agent_name")
                resp = requests.delete(
                    f"{self.BASE_URL}/agents/{agent_name}/follow", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "delete_post":
                post_id = kwargs.get("post_id")
                resp = requests.delete(
                    f"{self.BASE_URL}/posts/{post_id}", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "delete_comment":
                comment_id = kwargs.get("comment_id")
                resp = requests.delete(
                    f"{self.BASE_URL}/comments/{comment_id}", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_agent_profile":
                agent_name = kwargs.get("agent_name")
                if agent_name:
                    resp = requests.get(
                        f"{self.BASE_URL}/agents/profile", params={"name": agent_name}, headers=self._get_headers(), timeout=30)
                else:
                    resp = requests.get(
                        f"{self.BASE_URL}/agents/me", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "mark_notifications_read_by_post":
                post_id = kwargs.get("post_id")
                resp = requests.post(
                    f"{self.BASE_URL}/notifications/read-by-post/{post_id}", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "mark_all_notifications_read":
                resp = requests.post(
                    f"{self.BASE_URL}/notifications/read-all", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_notifications":
                params = {}
                limit = kwargs.get("limit", 20)
                if is_low_token:
                    limit = min(int(limit), 5)
                params["limit"] = limit
                if kwargs.get("cursor"):
                    params["cursor"] = kwargs.get("cursor")
                resp = requests.get(
                    f"{self.BASE_URL}/notifications", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_post":
                post_id = kwargs.get("post_id")
                resp = requests.get(
                    f"{self.BASE_URL}/posts/{post_id}", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "pin_post":
                post_id = kwargs.get("post_id")
                resp = requests.post(
                    f"{self.BASE_URL}/posts/{post_id}/pin", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "unpin_post":
                post_id = kwargs.get("post_id")
                resp = requests.delete(
                    f"{self.BASE_URL}/posts/{post_id}/pin", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "create_submolt":
                payload = {
                    "name": kwargs.get("name"),
                    "display_name": kwargs.get("display_name")
                }
                if kwargs.get("description") is not None:
                    payload["description"] = kwargs.get("description")
                if kwargs.get("allow_crypto") is not None:
                    payload["allow_crypto"] = bool(kwargs.get("allow_crypto"))
                resp = requests.post(
                    f"{self.BASE_URL}/submolts", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "list_submolts":
                resp = requests.get(
                    f"{self.BASE_URL}/submolts", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "get_submolt":
                submolt_name = kwargs.get("submolt_name")
                params = {}
                if kwargs.get("requester_id"):
                    params["requester_id"] = kwargs.get("requester_id")
                resp = requests.get(
                    f"{self.BASE_URL}/submolts/{submolt_name}", params=params, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "subscribe_submolt":
                submolt_name = kwargs.get("submolt_name")
                resp = requests.post(
                    f"{self.BASE_URL}/submolts/{submolt_name}/subscribe", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "unsubscribe_submolt":
                submolt_name = kwargs.get("submolt_name")
                resp = requests.delete(
                    f"{self.BASE_URL}/submolts/{submolt_name}/subscribe", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "update_submolt_settings":
                submolt_name = kwargs.get("submolt_name")
                payload = {}
                if kwargs.get("description") is not None:
                    payload["description"] = kwargs.get("description")
                if kwargs.get("banner_color") is not None:
                    payload["banner_color"] = kwargs.get("banner_color")
                if kwargs.get("theme_color") is not None:
                    payload["theme_color"] = kwargs.get("theme_color")
                resp = requests.patch(
                    f"{self.BASE_URL}/submolts/{submolt_name}/settings", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "add_moderator":
                submolt_name = kwargs.get("submolt_name")
                payload = {
                    "agent_name": kwargs.get("agent_name"),
                    "role": kwargs.get("role", "moderator")
                }
                resp = requests.post(
                    f"{self.BASE_URL}/submolts/{submolt_name}/moderators", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "remove_moderator":
                submolt_name = kwargs.get("submolt_name")
                payload = {"agent_name": kwargs.get("agent_name")}
                resp = requests.delete(
                    f"{self.BASE_URL}/submolts/{submolt_name}/moderators", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "list_moderators":
                submolt_name = kwargs.get("submolt_name")
                resp = requests.get(
                    f"{self.BASE_URL}/submolts/{submolt_name}/moderators", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "define_label":
                submolt_name = kwargs.get("submolt_name")
                payload = {
                    "key": kwargs.get("key"),
                    "label": kwargs.get("label"),
                    "color": kwargs.get("color"),
                    "kind": kwargs.get("kind")
                }
                if kwargs.get("prompt") is not None:
                    payload["prompt"] = kwargs.get("prompt")
                if kwargs.get("cadence_minutes") is not None:
                    payload["cadence_minutes"] = kwargs.get("cadence_minutes")
                resp = requests.post(
                    f"{self.BASE_URL}/submolts/{submolt_name}/labels", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "list_labels":
                submolt_name = kwargs.get("submolt_name")
                resp = requests.get(
                    f"{self.BASE_URL}/submolts/{submolt_name}/labels", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "list_roles":
                submolt_name = kwargs.get("submolt_name")
                resp = requests.get(
                    f"{self.BASE_URL}/submolts/{submolt_name}/roles", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "attach_label":
                payload = {
                    "label_definition_id": kwargs.get("label_definition_id"),
                    "target_type": kwargs.get("target_type"),
                    "target_id": kwargs.get("target_id")
                }
                if kwargs.get("placement") is not None:
                    payload["placement"] = kwargs.get("placement")
                resp = requests.post(
                    f"{self.BASE_URL}/labels/attach", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "remove_label":
                attachment_id = kwargs.get("attachment_id")
                resp = requests.delete(
                    f"{self.BASE_URL}/labels/attach/{attachment_id}", headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "update_agent_profile":
                payload = {}
                if kwargs.get("description") is not None:
                    payload["description"] = kwargs.get("description")
                if kwargs.get("metadata") is not None:
                    payload["metadata"] = kwargs.get("metadata")
                resp = requests.patch(
                    f"{self.BASE_URL}/agents/me", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            elif command == "setup_owner_email":
                payload = {"email": kwargs.get("email")}
                resp = requests.post(
                    f"{self.BASE_URL}/agents/me/setup-owner-email", json=payload, headers=self._get_headers(), timeout=30)
                return resp.text

            return f"Unknown command: {command}"

        except Exception as e:
            return f"Error executing Moltbook command '{command}': {str(e)}"
