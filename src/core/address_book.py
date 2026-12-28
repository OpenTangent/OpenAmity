import os
import json


class AddressBookManager:
    def __init__(self, agent_id=None, filepath=None):
        self.agent_id = agent_id
        if not filepath:
            from config import paths
            filepath = os.path.join(paths.get_base_dir_for(
                self.agent_id), "address_book.json")
        self.filepath = filepath
        self.ensure_file()

    def ensure_file(self):
        if not os.path.exists(self.filepath):
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            self.save_data({"contacts": []})

    def load_data(self):
        try:
            with open(self.filepath, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading address book: {e}")
            return {"contacts": []}

    def save_data(self, data):
        try:
            with open(self.filepath, 'w') as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error saving address book: {e}")

    def add_contact(self, phone_number, name, relationship="", custom_fields=None):
        data = self.load_data()

        # Clean phone number (strip whitespace, ensure starts with + if needed, etc)
        phone_number = phone_number.replace(" ", "").strip()

        # Check if exists
        for c in data["contacts"]:
            if c["phone_number"] == phone_number:
                return False, f"Contact with number {phone_number} already exists."

        contact = {
            "phone_number": phone_number,
            "name": name,
            "relationship": relationship,
            "custom_fields": custom_fields or {}
        }
        data["contacts"].append(contact)
        self.save_data(data)
        return True, f"Contact {name} ({phone_number}) added successfully."


    def update_contact(self, phone_number, name=None, relationship=None, custom_fields=None):
        data = self.load_data()
        phone_number = phone_number.replace(" ", "").strip()

        for c in data["contacts"]:
            if c["phone_number"] == phone_number:
                if name is not None:
                    c["name"] = name
                if relationship is not None:
                    c["relationship"] = relationship
                
                if custom_fields is not None:
                    c.setdefault("custom_fields", {})
                    for k, v in custom_fields.items():
                        if v is None:
                            c["custom_fields"].pop(k, None)
                        else:
                            c["custom_fields"][k] = v
                            
                self.save_data(data)
                return True, f"Contact {phone_number} updated."

        return False, f"Contact with number {phone_number} not found."

    def delete_contact(self, phone_number):
        data = self.load_data()
        phone_number = phone_number.replace(" ", "").strip()

        initial_count = len(data["contacts"])
        data["contacts"] = [c for c in data["contacts"]
                            if c["phone_number"] != phone_number]

        if len(data["contacts"]) < initial_count:
            self.save_data(data)
            return True, f"Contact {phone_number} deleted."
        return False, f"Contact with number {phone_number} not found."

    def lookup_by_number(self, phone_number):
        data = self.load_data()

        # Remove common characters, WhatsApp suffixes, and leading zeros
        def clean_num(n):
            if not isinstance(n, str):
                return ""
            n = n.replace(" ", "").replace("+", "").replace("-", "")
            n = n.replace("@c.us", "").replace("@g.us", "").replace("@lid", "")
            return n.lstrip("0").strip()

        p_clean = clean_num(phone_number)
        if not p_clean:
            return None

        p_is_digits = p_clean.isascii() and p_clean.isdigit()

        for c in data["contacts"]:
            c_clean = clean_num(c.get("phone_number", ""))
            if not c_clean:
                continue
            if c_clean == p_clean:
                return c
            # Allow local-vs-international suffix matching ONLY for numeric phone
            # numbers with at least 7 significant digits (prevents empty/short-code
            # substring collisions and protects non-numeric +OA- UIDs).
            if (
                p_is_digits
                and c_clean.isascii()
                and c_clean.isdigit()
                and min(len(c_clean), len(p_clean)) >= 7
                and (p_clean.endswith(c_clean) or c_clean.endswith(p_clean))
            ):
                return c
        return None

    def lookup_by_name(self, name):
        data = self.load_data()
        results = []
        name_lower = name.lower()
        for c in data["contacts"]:
            if name_lower in c["name"].lower():
                results.append(c)
        return results

    def list_all(self):
        return self.load_data().get("contacts", [])

    def search(self, query):
        data = self.load_data()
        results = []
        query_lower = query.lower()
        for c in data.get("contacts", []):
            match = False
            # Check basic fields
            if query_lower in c.get("name", "").lower():
                match = True
            elif query_lower in c.get("phone_number", "").lower():
                match = True
            elif query_lower in c.get("relationship", "").lower():
                match = True
            else:
                # Check custom fields
                custom_fields = c.get("custom_fields", {})
                for k, v in custom_fields.items():
                    if query_lower in str(k).lower() or query_lower in str(v).lower():
                        match = True
                        break
            
            if match:
                results.append(c)
                
        return results
