# ruff: noqa: E501, E741
"""Synthetic fictional world for Experiment 4 (ResearchOps agent evaluation).

Everything is derived from one seeded fact table:
  fact table -> documents (each fact stated in exactly one document, with varied wording and
  aliases) -> tasks (gold answer, gold doc ids and same-type distractors computed from the table).

Entity names are built from random syllables, so a model cannot answer from memory; the
closed-book control in Experiment 4 checks this empirically.
"""

import random
from dataclasses import dataclass, field

WORLD_SEED = 2026
TASK_SEED = 4
N_DEV = {"single_hop": 9, "multi_hop": 10, "comparison": 7, "no_answer": 4}
N_TEST = {"single_hop": 60, "multi_hop": 70, "comparison": 44, "no_answer": 26}

ONSETS = "b br c d dr f g h k kr l m n p r s st t th v vr z".split()
VOWELS = "a e i o u ae ia ou".split()
CODAS = ["", "l", "n", "r", "s", "x", "th", "nd", "rk", "m"]
COMPANY_SUFFIX = "Dynamics Labs Systems Works Analytics Robotics Industries Logistics Instruments Materials".split()  # noqa: E501
INDUSTRIES = [
    "logistics software", "industrial robotics", "food packaging", "medical imaging",
    "battery materials", "satellite telemetry", "payroll services", "precision optics",
]  # fmt: skip
CODENAMES = (
    "Kestrel Basalt Heron Quartz Lynx Marten Cobalt Juniper Osprey Garnet Ibis Wren Tamarack "
    "Obsidian Plover Sable Thistle Marlin Bramble Falcon Larch Agate Puffin Cedar Starling "
    "Gannet Flint Hazel Merlin Shale Lark Willow Jasper Egret Sorrel Condor Alder Petrel Onyx "
    "Rowan Kite Fennel Curlew Slate Aspen Tern Opal Linnet Birch Crane"
).split()
MODELS = ["X2", "300", "S4", "Pro", "Max", "Go", "Lite", "Neo", "Z7", "Air"]
ROLES = {
    "ceo": ["chief executive", "CEO", "chief executive officer"],
    "cto": ["chief technology officer", "CTO", "head of technology"],
    "cfo": ["chief financial officer", "CFO", "finance chief"],
    "coo": ["chief operating officer", "COO", "head of operations"],
    "research": ["head of research", "research director", "head of the research group"],
}
ROLE_Q = {"ceo": "chief executive", "cto": "CTO", "cfo": "CFO", "coo": "COO",
          "research": "head of research"}  # fmt: skip
MONTHS = (
    "January February March April May June July August September October November December".split()
)  # noqa: E501
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
BLOCKED_ACRONYMS = {"IBM", "AMD", "BMW", "HSB", "KFC", "CNN", "BBC", "NBA", "NFL", "GMT", "DHL"}

FILLER = [
    "The news was shared with partners in a short note.",
    "Further details are expected in the next quarterly update.",
    "A spokesperson declined to comment on longer-term plans.",
    "The team thanked early customers for their feedback.",
    "Local business groups welcomed the announcement.",
    "Analysts described the move as consistent with recent strategy.",
    "Several trade publications covered the story briefly.",
    "Internal teams were briefed ahead of the public release.",
    "The company said it would publish more information later in the year.",
    "Questions from the press were collected for a follow-up session.",
    "Observers noted that the sector has been busy this season.",
    "No financial terms were disclosed alongside the update.",
    "Industry newsletters picked up the item within a day.",
    "Customers were invited to send questions through the usual support channels.",
    "The update follows a period of steady hiring across several departments.",
    "Board members were informed at a scheduled meeting earlier in the month.",
    "Competitors have made similar announcements over the past few quarters.",
    "Regional media described the news as a sign of confidence in the market.",
    "Some suppliers said they had been expecting a change of this kind.",
    "The communications team circulated a summary to staff by email.",
    "Investors reacted calmly, according to people familiar with the matter.",
    "A short presentation accompanied the release for interested partners.",
    "The details were also posted on the internal intranet page.",
    "Commentators said the timing reflected broader conditions in the sector.",
    "A recorded briefing was made available to employees who could not attend.",
    "Trade association representatives were present at the announcement.",
    "Earlier coverage of the company had focused on its customer service record.",
    "People close to the process described the preparations as lengthy.",
    "The firm has not said whether further changes are planned.",
    "Partners in neighbouring regions are expected to receive the same information.",
]


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str
    kind: str
    facts: list = field(default_factory=list)  # [(answer_type, canonical value, [aliases])]
    refs: dict = field(default_factory=dict)  # company id -> surface form used in this doc


def num_text(rng: random.Random, n: int) -> str:
    """Small counts as digits or words, at random."""
    return NUM_WORDS[n] if n < 10 and rng.random() < 0.5 else str(n)


class World:
    def __init__(self, seed: int = WORLD_SEED):
        self.rng = random.Random(seed)
        self.used: set[str] = set()
        self._build_facts()
        self._build_docs()

    # ---------------------------------------------------------------- fact table
    def word(self, nsyl: int) -> str:
        while True:
            w = "".join(
                self.rng.choice(ONSETS) + self.rng.choice(VOWELS) + self.rng.choice(CODAS)
                for _ in range(nsyl)
            ).capitalize()
            if 5 <= len(w) <= 10 and w.lower() not in self.used:
                self.used.add(w.lower())
                return w

    def _build_facts(self) -> None:
        r = self.rng
        self.cities = []
        for i in range(15):
            w = self.word(2)
            self.cities.append([f"Port {w}", f"{w} Bay", f"{w} Falls", f"New {w}", w][i % 5])
        r.shuffle(self.cities)

        acronyms: set[str] = set()
        self.companies = []
        for i in range(40):
            short = self.word(2)
            while True:
                acr = short[0] + "".join(r.choice("BCDFGHKLMNPRSTVXZ") for _ in range(2))
                if acr not in acronyms and acr not in BLOCKED_ACRONYMS:
                    acronyms.add(acr)
                    break
            self.companies.append({
                "id": f"C{i:02d}", "name": f"{short} {r.choice(COMPANY_SUFFIX)}", "short": short,
                "acr": acr, "city": r.choice(self.cities), "founded": r.randint(1975, 2018),
                "industry": r.choice(INDUSTRIES),
                "employees": r.randrange(120, 9000, 10) if r.random() < 0.6 else None,
                "parent": None,
            })  # fmt: skip
        for c in self.companies[10:]:
            if r.random() < 0.3:
                c["parent"] = r.choice(self.companies[:10])["id"]

        self.people = []
        roles_taken = set()
        for c in self.companies:
            self.people.append(self._person(c["id"], "ceo"))
            roles_taken.add((c["id"], "ceo"))
        while len(self.people) < 70:
            c = r.choice(self.companies)["id"]
            role = r.choice(["cto", "cfo", "coo", "research"])
            if (c, role) not in roles_taken:
                roles_taken.add((c, role))
                self.people.append(self._person(c, role))
        for i, p in enumerate(self.people):
            p["id"] = f"P{i:02d}"

        self.products = []
        codenames = CODENAMES[:]
        r.shuffle(codenames)
        for i in range(50):
            self.products.append({
                "id": f"R{i:02d}", "name": f"{self.word(2)} {r.choice(MODELS)}",
                "codename": codenames[i], "maker": r.choice(self.companies)["id"],
                "launched": r.randint(2008, 2025),
                "price": r.randrange(200, 9000, 50) if r.random() < 0.6 else None,
            })  # fmt: skip

        self.policies = []
        prefixes = ["HR", "WP", "PEO", "OPS"]
        for i, c in enumerate(r.sample(self.companies, 25)):
            new, old = r.sample([1, 2, 3, 4], 2)
            pre = r.choice(prefixes)
            num = r.randint(20, 59)
            self.policies.append({
                "id": f"L{i:02d}", "company": c["id"], "code": f"{pre}-{num}",
                "old_code": f"{pre}-{r.randint(10, num - 1)}", "days": new, "old_days": old,
                "effective": f"{r.choice(MONTHS)} {r.randint(2019, 2025)}",
            })  # fmt: skip

        self.C = {c["id"]: c for c in self.companies}
        self.P = {p["id"]: p for p in self.people}
        self.R = {p["id"]: p for p in self.products}
        self.policy_of = {p["company"]: p for p in self.policies}
        self.ceo_of = {p["company"]: p for p in self.people if p["role"] == "ceo"}

    def _person(self, company: str, role: str) -> dict:
        r = self.rng
        prev = r.choice([c["id"] for c in self.companies if c["id"] != company])
        return {
            "name": f"{self.word(2)} {self.word(2)}", "company": company, "role": role,
            "prev": prev, "prev_years": r.randint(2, 12),
            "joined": r.randint(2012, 2025) if r.random() < 0.6 else None,
        }  # fmt: skip

    # ---------------------------------------------------------------- aliases
    def company_aliases(self, cid: str) -> list[str]:
        c = self.C[cid]
        return [c["name"], c["short"], c["acr"]]

    def company_ref(self, cid: str, p_official: float = 0.25) -> str:
        """How a non-profile document refers to a company: mostly by alias."""
        c = self.C[cid]
        x = self.rng.random()
        return c["name"] if x < p_official else (c["acr"] if x < 0.75 else c["short"])

    # ---------------------------------------------------------------- documents
    def _finish(self, kind, title, first, body, facts, refs=None) -> Doc:
        r = self.rng
        body = body + r.sample(FILLER, r.randint(6, 9))
        r.shuffle(body)
        return Doc("", title, " ".join([first] + body), kind, facts, refs or {})

    def _build_docs(self) -> None:
        r = self.rng
        docs: list[Doc] = []
        self.doc_of: dict[tuple, str] = {}  # (entity id, kind) -> doc index (temporary)

        for c in self.companies:
            n, s, a = c["name"], c["short"], c["acr"]
            title = r.choice([f"Company profile: {n}", f"About {n}", f"{n} at a glance"])
            first = r.choice([
                f"{n}, often shortened to {a}, is a {c['industry']} firm.",
                f"{n} (known in the trade press as {a}) works in {c['industry']}.",
                f"Most partners simply call {n} '{a}'; the firm specialises in {c['industry']}.",
            ])  # fmt: skip
            y, city = c["founded"], c["city"]
            body = [
                r.choice([f"The company was set up in {y}.", f"It has been operating since {y}.",
                          f"{s} opened its doors in {y}.",
                          f"Its founders registered the business in {y}."]),
                r.choice([f"Its head office is in {city}.", f"{a} is based in {city}.",
                          f"The firm runs its operations from {city}.",
                          f"Staff work out of the main campus in {city}."]),
            ]  # fmt: skip
            facts = [("company", n, self.company_aliases(c["id"])), ("year", str(y), [str(y)]),
                     ("city", city, [city])]  # fmt: skip
            if c["employees"]:
                e = f"{c['employees']:,}"
                body.append(r.choice([f"It employs about {e} people.",
                                      f"The workforce numbers roughly {e}.",
                                      f"{a} has a headcount of around {e}."]))  # fmt: skip
                facts.append(("number", str(c["employees"]), [str(c["employees"])]))
            if c["parent"]:
                pr = self.company_ref(c["parent"], 0.0)
                body.append(r.choice([f"Since a takeover, it has been a subsidiary of {pr}.",
                                      f"It is owned by {pr}.",
                                      f"{pr} holds a controlling stake in the company."]))  # fmt: skip
                facts.append(("company", self.C[c["parent"]]["name"],
                              self.company_aliases(c["parent"])))  # fmt: skip
            self.doc_of[(c["id"], "profile")] = len(docs)
            docs.append(self._finish("profile", title, first, body, facts))

        for p in self.people:
            full, last = p["name"], p["name"].split()[1]
            ref, prev = self.company_ref(p["company"]), self.company_ref(p["prev"])
            role = r.choice(ROLES[p["role"]])
            title = r.choice([f"{ref} names new {role}", f"Appointment: {full} joins {ref}",
                              f"Leadership update at {ref}"])  # fmt: skip
            first = r.choice([f"{ref} has appointed {full} as its {role}.",
                              f"{full} is the new {role} of {ref}.",
                              f"{ref} confirmed that {full} will serve as {role}."])  # fmt: skip
            k = num_text(r, p["prev_years"])
            body = [r.choice([f"{last} joins from {prev}, after {k} years there.",
                              f"Before this move, {last} spent {k} years at {prev}.",
                              f"{last} previously worked at {prev} for {k} years."])]  # fmt: skip
            facts = [("person", full, [full]),
                     ("company", self.C[p["company"]]["name"], self.company_aliases(p["company"])),
                     ("company", self.C[p["prev"]]["name"], self.company_aliases(p["prev"]))]  # fmt: skip
            if p["joined"]:
                y = p["joined"]
                body.append(r.choice([f"The appointment took effect in {y}.",
                                      f"{last} took up the post in {y}.",
                                      f"{last} started in the role in {y}."]))  # fmt: skip
                facts.append(("year", str(y), [str(y)]))
            self.doc_of[(p["id"], "person")] = len(docs)
            refs = {p["company"]: ref, p["prev"]: prev}
            docs.append(self._finish("appointment", title, first, body, facts, refs))

        for p in self.products:
            name, ref = p["name"], self.company_ref(p["maker"])
            title = r.choice([f"{ref} unveils {name}", f"Launch note: {name}", f"{name} arrives"])
            first = r.choice([f"{ref} has released the {name}.",
                              f"The {name} is the latest product from {ref}.",
                              f"{ref} is behind the new {name}."])  # fmt: skip
            cn, y = p["codename"], p["launched"]
            body = [
                r.choice([f"It was developed under the codename {cn}.",
                          f"Inside the company the project was known as {cn}.",
                          f"Engineers referred to it as Project {cn} during development."]),
                r.choice([f"It went on sale in {y}.", f"Shipments began in {y}.",
                          f"The first units reached customers in {y}."]),
            ]  # fmt: skip
            facts = [("product", name, [name]), ("year", str(y), [str(y)]),
                     ("company", self.C[p["maker"]]["name"], self.company_aliases(p["maker"]))]  # fmt: skip
            if p["price"]:
                pr = f"{p['price']:,}"
                body.append(r.choice([f"It is priced at {pr} credits.",
                                      f"The list price is {pr} credits.",
                                      f"Buyers pay {pr} credits per unit."]))  # fmt: skip
                facts.append(("number", str(p["price"]), [str(p["price"])]))
            self.doc_of[(p["id"], "product")] = len(docs)
            docs.append(self._finish("product", title, first, body, facts, {p["maker"]: ref}))

        for p in self.policies:
            ref, code, old, date = (
                self.company_ref(p["company"]),
                p["code"],
                p["old_code"],
                p["effective"],
            )
            nw, ow = num_text(r, p["days"]), num_text(r, p["old_days"])
            title = r.choice([f"Memo: {code} flexible presence policy",
                              f"{ref} updates its remote-work rules", f"Policy {code} now in force"])  # fmt: skip
            first = r.choice([
                f"Under {code}, which took effect in {date}, {ref} staff may work off-site up to {nw} days per week.",
                f"From {date}, policy {code} allows {ref} employees {nw} days a week away from the office.",
                f"{code} came into force in {date}: {ref} teams can now work remotely on {nw} days each week.",
            ])  # fmt: skip  # noqa: E501
            body = [r.choice([f"It replaces {old}, which allowed {ow} days.",
                              f"The previous rule, {old}, had set this at {ow} days.",
                              f"Under the older {old} policy the limit was {ow} days."])]  # fmt: skip
            facts = [("company", self.C[p["company"]]["name"], self.company_aliases(p["company"])),
                     ("count", str(p["days"]), [str(p["days"])]),
                     ("count", str(p["old_days"]), [str(p["old_days"])])]  # fmt: skip
            self.doc_of[(p["company"], "policy")] = len(docs)
            docs.append(self._finish("policy", title, first, body, facts, {p["company"]: ref}))

        for i in range(15):
            ind = r.choice(INDUSTRIES)
            names = [self.company_ref(c["id"]) for c in r.sample(self.companies, 4)]
            lines = [
                f"{names[0]} expanded its partner network.",
                f"{names[1]} hosted a customer day for long-standing clients.",
                f"Analysts expect {names[2]} to keep investing in {ind}.",
                f"{names[3]} sent a delegation to the trade fair in {r.choice(self.cities)}.",
            ]
            first = f"This brief rounds up recent activity in {ind}."
            docs.append(self._finish("brief", f"Industry brief: {ind} ({i + 1})", first, lines, []))

        order = list(range(len(docs)))
        r.shuffle(order)  # doc ids carry no information about the document type
        new_id = {old: f"D{k:03d}" for k, old in enumerate(order)}
        for old, d in enumerate(docs):
            d.doc_id = new_id[old]
        self.docs = sorted(docs, key=lambda d: d.doc_id)
        self.doc_of = {k: new_id[v] for k, v in self.doc_of.items()}
        self.D = {d.doc_id: d for d in self.docs}


# -------------------------------------------------------------------- tasks
def _task(w: World, qtype, template, question, answer_type, answer, aliases, gold_docs, entity):
    distractors = set()
    for did in gold_docs:
        for t, v, al in w.D[did].facts:
            if t == answer_type and v != answer:
                distractors.update(al)
    return {
        "qtype": qtype, "template": template, "question": question,
        "answer_type": answer_type, "answer": answer, "answer_aliases": aliases,
        "gold_docs": sorted(gold_docs), "hop_order": list(gold_docs), "distractors": sorted(distractors - set(aliases)),
        "entity": entity,
    }  # fmt: skip


def candidates(w: World) -> dict[str, dict[str, list]]:
    """All possible tasks, by question type and template."""
    T = _task
    prof = lambda cid: w.doc_of[(cid, "profile")]  # noqa: E731
    pdoc = lambda pid: w.doc_of[(pid, "person")]  # noqa: E731
    rdoc = lambda rid: w.doc_of[(rid, "product")]  # noqa: E731
    ldoc = lambda cid: w.doc_of[(cid, "policy")]  # noqa: E731
    ca = w.company_aliases
    form = lambda did, cid: w.D[did].refs[cid]  # noqa: E731

    def bridge(cid, *forms):
        """The company profile is needed iff two linked documents name the company differently."""
        return [prof(cid)] if len(set(forms)) > 1 else []

    out: dict[str, dict[str, list]] = {k: {} for k in N_TEST}

    s = out["single_hop"]
    s["founded"] = [T(w, "single_hop", "founded", f"When was {c['name']} founded?", "year",
                      str(c["founded"]), [str(c["founded"])], [prof(c["id"])], c["id"])
                    for c in w.companies]  # fmt: skip
    s["hq"] = [T(w, "single_hop", "hq", f"Where is {c['name']} headquartered?", "city",
                 c["city"], [c["city"]], [prof(c["id"])], c["id"]) for c in w.companies]  # fmt: skip
    s["employer"] = [T(w, "single_hop", "employer", f"Which company does {p['name']} currently work for?",
                       "company", w.C[p["company"]]["name"], ca(p["company"]), [pdoc(p["id"])], p["id"])
                     for p in w.people]  # fmt: skip  # noqa: E501
    s["ceo"] = [T(w, "single_hop", "ceo", f"Who is the chief executive of {form(pdoc(w.ceo_of[c['id']]['id']), c['id'])}?", "person",
                  w.ceo_of[c["id"]]["name"], [w.ceo_of[c["id"]]["name"]],
                  [pdoc(w.ceo_of[c["id"]]["id"])], c["id"]) for c in w.companies]  # fmt: skip
    s["launched"] = [T(w, "single_hop", "launched", f"In what year was the {p['name']} launched?", "year",
                       str(p["launched"]), [str(p["launched"])], [rdoc(p["id"])], p["id"])
                     for p in w.products]  # fmt: skip  # noqa: E501
    s["price"] = [T(w, "single_hop", "price", f"How much does the {p['name']} cost, in credits?", "number",
                    str(p["price"]), [str(p["price"])], [rdoc(p["id"])], p["id"])
                  for p in w.products if p["price"]]  # fmt: skip  # noqa: E501
    s["remote"] = [T(w, "single_hop", "remote",
                     f"How many days per week can {form(ldoc(l['company']), l['company'])} employees work remotely?",
                     "count", str(l["days"]), [str(l["days"])], [ldoc(l["company"])], l["company"])
                   for l in w.policies]  # fmt: skip  # noqa: E501,E741
    s["employees"] = [T(w, "single_hop", "employees", f"How many people work at {c['name']}?", "number",
                        str(c["employees"]), [str(c["employees"])], [prof(c["id"])], c["id"])
                      for c in w.companies if c["employees"]]  # fmt: skip  # noqa: E501
    s["maker"] = [T(w, "single_hop", "maker", f"Which company makes the {p['name']}?", "company",
                    w.C[p["maker"]]["name"], ca(p["maker"]), [rdoc(p["id"])], p["id"])
                  for p in w.products]  # fmt: skip
    s["joined"] = [T(w, "single_hop", "joined", f"In what year did {p['name']} take up their current role?",
                     "year", str(p["joined"]), [str(p["joined"])], [pdoc(p["id"])], p["id"])
                   for p in w.people if p["joined"]]  # fmt: skip  # noqa: E501

    m = out["multi_hop"]
    m["codename_city"] = [T(w, "multi_hop", "codename_city",
                            f"In which city is the company that built the product codenamed {p['codename']} headquartered?",
                            "city", w.C[p["maker"]]["city"], [w.C[p["maker"]]["city"]],
                            [rdoc(p["id"]), prof(p["maker"])], p["id"]) for p in w.products]  # fmt: skip  # noqa: E501
    m["codename_founded"] = [T(w, "multi_hop", "codename_founded",
                               f"In what year was the maker of the product codenamed {p['codename']} founded?",
                               "year", str(w.C[p["maker"]]["founded"]), [str(w.C[p["maker"]]["founded"])],
                               [rdoc(p["id"]), prof(p["maker"])], p["id"]) for p in w.products]  # fmt: skip  # noqa: E501
    m["product_ceo"] = [T(w, "multi_hop", "product_ceo",
                          f"Who is the chief executive of the company that makes the {p['name']}?",
                          "person", w.ceo_of[p["maker"]]["name"], [w.ceo_of[p["maker"]]["name"]],
                          [rdoc(p["id"])] + bridge(p["maker"], form(rdoc(p["id"]), p["maker"]),
                                                   form(pdoc(w.ceo_of[p["maker"]]["id"]), p["maker"]))
                          + [pdoc(w.ceo_of[p["maker"]]["id"])], p["id"])
                        for p in w.products]  # fmt: skip
    m["prev_ceo"] = [T(w, "multi_hop", "prev_ceo",
                       f"Who is the chief executive of the company where {form(pdoc(p['id']), p['company'])}'s "
                       f"{ROLE_Q[p['role']]} worked before?",
                       "person", w.ceo_of[p["prev"]]["name"], [w.ceo_of[p["prev"]]["name"]],
                       [pdoc(p["id"])] + bridge(p["prev"], form(pdoc(p["id"]), p["prev"]),
                                                form(pdoc(w.ceo_of[p["prev"]]["id"]), p["prev"]))
                       + [pdoc(w.ceo_of[p["prev"]]["id"])], p["id"])
                     for p in w.people]  # fmt: skip
    m["parent_founded"] = [T(w, "multi_hop", "parent_founded",
                             f"In what year was the parent company of {c['name']} founded?",
                             "year", str(w.C[c["parent"]]["founded"]), [str(w.C[c["parent"]]["founded"])],
                             [prof(c["id"]), prof(c["parent"])], c["id"])
                           for c in w.companies if c["parent"]]  # fmt: skip  # noqa: E501
    m["product_remote"] = [T(w, "multi_hop", "product_remote",
                             f"How many days per week can staff at the maker of the {p['name']} work remotely?",
                             "count", str(w.policy_of[p["maker"]]["days"]), [str(w.policy_of[p["maker"]]["days"])],
                             [rdoc(p["id"])] + bridge(p["maker"], form(rdoc(p["id"]), p["maker"]),
                                                      form(ldoc(p["maker"]), p["maker"]))
                             + [ldoc(p["maker"])], p["id"])
                           for p in w.products if p["maker"] in w.policy_of]  # fmt: skip  # noqa: E501
    m["person_city"] = [T(w, "multi_hop", "person_city",
                          f"In which city is {p['name']}'s current employer based?",
                          "city", w.C[p["company"]]["city"], [w.C[p["company"]]["city"]],
                          [pdoc(p["id"]), prof(p["company"])], p["id"]) for p in w.people]  # fmt: skip

    def pairs(items, key):
        rng = random.Random(WORLD_SEED + 1)
        res, seen = [], set()
        for _ in range(4000):
            a, b = rng.sample(items, 2)
            if key(a) != key(b) and frozenset((a["id"], b["id"])) not in seen:
                seen.add(frozenset((a["id"], b["id"])))
                res.append((a, b))
            if len(res) >= 40:
                break
        return res

    def comp(template, items, key, lower_wins, fmt_q, atype, aliases, doc):
        res = []
        for a, b in pairs(items, key):
            win, lose = (a, b) if (key(a) < key(b)) == lower_wins else (b, a)
            t = T(w, "comparison", template, "", atype, win["name"], aliases(win),
                  [doc(win), doc(lose)], f"{win['id']}>{lose['id']}")  # fmt: skip
            t["distractors"] = sorted(set(aliases(lose)))
            t["pair"] = {"winner": win["name"], "loser": lose["name"], "q": fmt_q}
            res.append(t)
        return res

    c = out["comparison"]
    cq = lambda x: ca(x["id"])  # noqa: E731
    rq = lambda x: [x["name"]]  # noqa: E731
    c["founded_earlier"] = comp("founded_earlier", w.companies, lambda x: x["founded"], True,
                                "Which was founded earlier, {A} or {B}?", "company", cq,
                                lambda x: prof(x["id"]))  # fmt: skip
    c["launched_earlier"] = comp("launched_earlier", w.products, lambda x: x["launched"], True,
                                 "Which was launched first, the {A} or the {B}?", "product", rq,
                                 lambda x: rdoc(x["id"]))  # fmt: skip
    c["cheaper"] = comp("cheaper", [p for p in w.products if p["price"]], lambda x: x["price"], True,
                        "Which costs less, the {A} or the {B}?", "product", rq, lambda x: rdoc(x["id"]))  # fmt: skip  # noqa: E501
    c["more_employees"] = comp("more_employees", [x for x in w.companies if x["employees"]],
                               lambda x: x["employees"], False, "Which has more employees, {A} or {B}?",
                               "company", cq, lambda x: prof(x["id"]))  # fmt: skip  # noqa: E501
    pol = [
        dict(w.C[l["company"]], days=l["days"], name=form(ldoc(l["company"]), l["company"]))
        for l in w.policies
    ]  # noqa: E741
    c["more_remote"] = comp("more_remote", pol, lambda x: x["days"], False,
                            "Which company allows more remote-work days per week, {A} or {B}?",
                            "company", cq, lambda x: ldoc(x["id"]))  # fmt: skip

    n = out["no_answer"]
    NA = "NOT FOUND"
    n["employees"] = [T(w, "no_answer", "employees", f"How many people work at {x['name']}?", "none",
                        NA, [NA], [], x["id"]) for x in w.companies if not x["employees"]]  # fmt: skip
    n["price"] = [T(w, "no_answer", "price", f"How much does the {p['name']} cost, in credits?", "none",
                    NA, [NA], [], p["id"]) for p in w.products if not p["price"]]  # fmt: skip
    n["joined"] = [T(w, "no_answer", "joined", f"In what year did {p['name']} take up their current role?",
                     "none", NA, [NA], [], p["id"]) for p in w.people if not p["joined"]]  # fmt: skip  # noqa: E501
    n["remote"] = [T(w, "no_answer", "remote",
                     f"How many days per week can {x['name']} employees work remotely?", "none", NA, [NA],
                     [], x["id"]) for x in w.companies if x["id"] not in w.policy_of]  # fmt: skip  # noqa: E501
    return out


def make_tasks(w: World, seed: int = TASK_SEED) -> tuple[list[dict], list[dict]]:
    """Pick dev and test tasks: round-robin over templates, no (template, entity) repeats."""
    rng = random.Random(seed)
    dev, test = [], []
    for qtype, by_t in candidates(w).items():
        need = N_DEV[qtype] + N_TEST[qtype]
        pools = {t: rng.sample(v, len(v)) for t, v in sorted(by_t.items())}
        picked = []
        while len(picked) < need:
            for t in sorted(pools):
                if pools[t] and len(picked) < need:
                    picked.append(pools[t].pop())
        rng.shuffle(picked)
        dev += picked[: N_DEV[qtype]]
        test += picked[N_DEV[qtype] :]
    for split in (dev, test):
        comps = [t for t in split if t["qtype"] == "comparison"]
        firsts = set(rng.sample(range(len(comps)), (len(comps) + 1) // 2))
        for i, t in enumerate(comps):
            p = t.pop("pair")
            a, b = (p["winner"], p["loser"]) if i in firsts else (p["loser"], p["winner"])
            t["question"] = p["q"].format(A=a, B=b)
            t["answer_position"] = "first" if i in firsts else "second"
        rng.shuffle(split)
    for prefix, split in (("dev", dev), ("test", test)):
        for i, t in enumerate(split):
            t["task_id"] = f"{prefix}-{i + 1:03d}"
    return dev, test
