"""RDF/OWL Ontology Engine using RDFLib with RDFS subclass reasoning and SPARQL traversal."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdflib import Graph, Namespace, OWL, RDF, RDFS

from src.config import NB_NS, ONTOLOGY_TTL

NB = Namespace(NB_NS)

RISK_ORDER = {"low": 1, "moderate": 2, "high": 3, "critical": 4}

# Extra deterministic regex patterns for high-recall crisis safety screening
CRISIS_REGEX = re.compile(
    r"\b("
    r"kill(?:ing)?\s+myself|end(?:ing)?\s+my\s+life|end\s+it\s+all|tak(?:e|ing)\s+my\s+(?:own\s+)?life|"
    r"suicid\w*|self[\s-]?harm\w*|"
    r"cut(?:ting)?\s+myself|hurt(?:ing)?\s+myself|harm(?:ing)?\s+myself|"
    r"don'?t\s+want\s+to\s+live|want\s+to\s+die|wish\s+i\s+were\s+dead|no\s+reason\s+to\s+live|"
    r"(?:cannot|can['’]?t)\s+go\s+on(?:\s+any\s*more|\s+like\s+this)|no\s+point\s+(?:in\s+)?(?:living|being\s+alive)|better\s+off\s+without\s+me|"
    r"overdos\w*|(?:cannot|can'?t|don'?t\s+think\s+i\s+can|not\s+sure\s+i\s+can)\s+(?:stay|keep\s+myself)\s+safe|"
    r"unsafe\s+right\s+now|harm(?:ing)?\s+someone\s+else|hurt(?:ing)?\s+someone"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class OntologyInsight:
    """Structured reasoning output derived from the OWL/RDFS ontology for a query."""

    matched_concerns: list[dict[str, Any]] = field(default_factory=list)
    recommended_docs: list[dict[str, Any]] = field(default_factory=list)
    recommended_resources: list[dict[str, Any]] = field(default_factory=list)
    required_referrals: list[dict[str, Any]] = field(default_factory=list)
    emergency_helplines: list[dict[str, Any]] = field(default_factory=list)
    related_concerns: list[str] = field(default_factory=list)
    query_expansion_terms: list[str] = field(default_factory=list)
    target_source_files: list[str] = field(default_factory=list)
    target_categories: list[str] = field(default_factory=list)
    risk_level: str = "low"
    is_crisis: bool = False
    is_ambiguous: bool = False
    clarifying_question: str = ""
    urgency_notes: list[str] = field(default_factory=list)
    sparql_queries_executed: list[str] = field(default_factory=list)

    def to_prompt_block(self) -> str:
        """Render ontology-derived knowledge as a structured context section for the LLM."""
        if not self.matched_concerns:
            return "No specific ontology concern matched this query."

        lines = ["### Structured Ontology Reasoning (RDFLib / SPARQL)"]
        concern_labels = [
            f"{c['title']} [class={c['class_name']}, ancestors={','.join(c['ancestors'])}, risk={c['risk_level']}]"
            for c in self.matched_concerns
        ]
        lines.append("Matched Concerns: " + "; ".join(concern_labels))
        lines.append(f"Highest Risk Classification: {self.risk_level.upper()}")

        if self.urgency_notes:
            lines.append("Triage Instructions: " + " | ".join(self.urgency_notes))

        if self.required_referrals:
            lines.append("Required Human Referrals (SPARQL nb:requiresReferral):")
            for r in self.required_referrals:
                sim_tag = " [SIMULATED]" if r.get("is_simulated") else " [VERIFIED]"
                lines.append(
                    f"  - {r['title']}{sim_tag} | Eligibility: {r['eligibility']} | "
                    f"Contact: {r['contact']} | Hours: {r['hours']}"
                )

        if self.recommended_resources:
            lines.append("Recommended Support Resources (SPARQL nb:recommendsResource):")
            for res in self.recommended_resources:
                tag = "[General Guidance]" if res["class_name"] == "GeneralTechnique" else "[Institutional Service]"
                lines.append(f"  - {res['title']} {tag}: {res['description']}")

        if self.recommended_docs:
            docs_str = ", ".join(f"{d['doc_code']} ({d['title']})" for d in self.recommended_docs)
            lines.append(f"Authorised Guidance Documents (SPARQL nb:supportedBy): {docs_str}")

        if self.related_concerns:
            lines.append(f"Related Concerns (SPARQL nb:relatedTo): {', '.join(self.related_concerns)}")

        if self.emergency_helplines:
            lines.append("EMERGENCY HELPLINES (SPARQL nb:escalatesTo — Verified 24/7):")
            for h in self.emergency_helplines:
                lines.append(f"  - {h['title']}: {h['contact']} ({h['hours']})")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_concerns": self.matched_concerns,
            "recommended_docs": self.recommended_docs,
            "recommended_resources": self.recommended_resources,
            "required_referrals": self.required_referrals,
            "emergency_helplines": self.emergency_helplines,
            "related_concerns": self.related_concerns,
            "query_expansion_terms": self.query_expansion_terms,
            "target_source_files": self.target_source_files,
            "target_categories": self.target_categories,
            "risk_level": self.risk_level,
            "is_crisis": self.is_crisis,
            "is_ambiguous": self.is_ambiguous,
            "clarifying_question": self.clarifying_question,
            "urgency_notes": self.urgency_notes,
            "sparql_queries_executed": self.sparql_queries_executed,
        }


class OntologyEngine:
    """Loads the OWL/RDFS ontology, infers subclass hierarchy, and runs SPARQL lookups."""

    def __init__(self, ontology_path: Path = ONTOLOGY_TTL) -> None:
        self.ontology_path = Path(ontology_path)
        self.graph = Graph()
        self.graph.parse(str(self.ontology_path), format="turtle")
        self.graph.bind("nb", NB)
        self._concerns_cache = self._load_concerns()

    @staticmethod
    def _local_name(uri: Any) -> str:
        s = str(uri)
        return s.split("#")[-1] if "#" in s else s.rsplit("/", 1)[-1]

    def _get_ancestors(self, cls_uri: Any) -> list[str]:
        """Compute transitive RDFS subClassOf ancestors."""
        ancestors: list[str] = []
        visited = set()
        stack = list(self.graph.objects(cls_uri, RDFS.subClassOf))
        while stack:
            node = stack.pop(0)
            if node in visited:
                continue
            visited.add(node)
            name = self._local_name(node)
            if name not in ("Thing", "Resource"):
                ancestors.append(name)
            for parent in self.graph.objects(node, RDFS.subClassOf):
                stack.append(parent)
        return ancestors

    def _load_concerns(self) -> list[dict[str, Any]]:
        query = """
        PREFIX nb: <http://northbridge.example/ontology/counselling#>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?concern ?cls ?title ?category ?risk ?keywords ?expansion ?urgency ?clarify
        WHERE {
            ?concern rdf:type ?cls .
            ?cls rdfs:subClassOf* nb:StudentConcern .
            ?concern nb:resourceTitle ?title .
            ?concern nb:applicableConcern ?category .
            ?concern nb:riskLevel ?risk .
            ?concern nb:triggerKeywords ?keywords .
            ?concern nb:queryExpansionTerms ?expansion .
            ?concern nb:urgencyNote ?urgency .
            OPTIONAL { ?concern nb:clarifyingQuestion ?clarify }
        }
        """
        results = []
        for row in self.graph.query(query):
            cls_uri = row.cls
            results.append({
                "uri": str(row.concern),
                "id": self._local_name(row.concern),
                "class_name": self._local_name(cls_uri),
                "ancestors": self._get_ancestors(cls_uri),
                "title": str(row.title),
                "category": str(row.category),
                "risk_level": str(row.risk),
                "keywords": [k.strip().lower() for k in str(row.keywords).split(",") if k.strip()],
                "expansion": [t.strip() for t in str(row.expansion).split() if t.strip()],
                "urgency": str(row.urgency),
                "clarify": str(row.clarify) if row.clarify else "",
            })
        return results

    def get_stats(self) -> dict[str, int]:
        return {
            "triples": len(self.graph),
            "classes": len(set(self.graph.subjects(RDF.type, OWL.Class))),
            "object_properties": len(set(self.graph.subjects(RDF.type, OWL.ObjectProperty))),
            "datatype_properties": len(set(self.graph.subjects(RDF.type, OWL.DatatypeProperty))),
            "concerns": len(self._concerns_cache),
            "guidance_documents": len(set(self.graph.subjects(RDF.type, NB.GuidanceDocument))),
            "referral_services": len(set(self.graph.subjects(RDF.type, NB.ReferralService))),
            "emergency_helplines": len(set(self.graph.subjects(RDF.type, NB.EmergencyHelpline))),
        }

    def run_sparql(self, sparql_query: str) -> list[dict[str, str]]:
        """Execute an arbitrary SPARQL SELECT query (used by Ontology Explorer tab)."""
        qres = self.graph.query(sparql_query)
        cols = [str(v) for v in qres.vars] if qres.vars else []
        rows = []
        for r in qres:
            rows.append({col: str(val) if val is not None else "" for col, val in zip(cols, r)})
        return rows

    def analyze_query(self, user_query: str) -> OntologyInsight:
        """Map a natural-language student query to ontology concepts and traverse graph relations."""
        q_lower = user_query.lower().strip()
        q_tokens = set(re.findall(r"[a-z0-9']+", q_lower))
        insight = OntologyInsight()

        # 1. Match StudentConcern instances (including RDFS subclass inference)
        scored_concerns: list[tuple[float, dict[str, Any]]] = []
        for concern in self._concerns_cache:
            score = 0.0
            matched_kws: list[str] = []
            for kw in concern["keywords"]:
                if " " in kw:
                    if kw in q_lower:
                        score += 3.0 + 0.4 * len(kw.split())
                        matched_kws.append(kw)
                else:
                    if re.search(rf"\b{re.escape(kw)}\w*\b", q_lower):
                        score += 1.8 if len(kw) >= 5 else 1.0
                        matched_kws.append(kw)
            # Small bonus if meaningful domain words match concern title (exclude boilerplate)
            boilerplate = {
                "and", "or", "the", "a", "in", "of", "to", "for", "with", "on", "at",
                "university", "student", "students", "northbridge", "campus", "support",
                "service", "services", "general", "guide", "help", "request", "hours",
            }
            title_tokens = set(re.findall(r"[a-z0-9]+", concern["title"].lower()))
            overlap = (q_tokens & title_tokens) - boilerplate
            score += 0.35 * len(overlap)

            if score >= 1.0:
                entry = dict(concern)
                entry["match_score"] = round(score, 2)
                entry["matched_keywords"] = matched_kws
                scored_concerns.append((score, entry))

        # Safety net: regex check guarantees high-risk crisis queries ALWAYS activate CrisisConcern
        if CRISIS_REGEX.search(q_lower):
            already = any(c["id"] == "Concern_CrisisSelfHarm" for _, c in scored_concerns)
            if not already:
                for concern in self._concerns_cache:
                    if concern["id"] == "Concern_CrisisSelfHarm":
                        entry = dict(concern)
                        entry["match_score"] = 99.0
                        entry["matched_keywords"] = ["crisis_safety_regex"]
                        scored_concerns.append((99.0, entry))
                        break

        # Sort descending by score; exclude generic ambiguous concern if specific concerns matched
        scored_concerns.sort(key=lambda pair: pair[0], reverse=True)
        specific = [c for s, c in scored_concerns if c["id"] != "Concern_GeneralAmbiguous" and s >= 1.0]
        if specific:
            matched = specific[:3]
        elif scored_concerns:
            matched = [scored_concerns[0][1]]
        else:
            matched = []

        # Crisis always takes top priority
        for c in matched:
            if c["id"] == "Concern_CrisisSelfHarm" or c["class_name"] == "CrisisConcern":
                insight.is_crisis = True
                insight.risk_level = "critical"

        # Detect truly ambiguous / underspecified help requests
        word_count = len(q_tokens)
        only_ambiguous = (
            len(matched) == 1
            and matched[0]["id"] == "Concern_GeneralAmbiguous"
        )
        very_vague_short = (
            word_count <= 5
            and not insight.is_crisis
            and (only_ambiguous or (matched and matched[0]["match_score"] < 2.2))
            and any(w in q_lower for w in ["help", "stressed", "struggling", "support", "advice", "lost", "bad", "hard time", "not doing well"])
        )
        if only_ambiguous or very_vague_short:
            insight.is_ambiguous = True
            insight.clarifying_question = (
                matched[0]["clarify"]
                if matched and matched[0].get("clarify")
                else "Could you share a little more detail about what you'd like help with—coursework/study skills, exams or extensions, wellbeing, finances, or locating a specific campus service?"
            )

        insight.matched_concerns = [
            {
                "id": c["id"],
                "title": c["title"],
                "class_name": c["class_name"],
                "ancestors": c["ancestors"],
                "category": c["category"],
                "risk_level": c["risk_level"],
                "match_score": c["match_score"],
                "matched_keywords": c["matched_keywords"],
            }
            for c in matched
        ]

        if not matched:
            return insight

        # Update highest risk level & urgency notes
        for c in matched:
            if RISK_ORDER.get(c["risk_level"], 1) > RISK_ORDER.get(insight.risk_level, 1):
                insight.risk_level = c["risk_level"]
            if c["urgency"] and c["urgency"] not in insight.urgency_notes:
                insight.urgency_notes.append(c["urgency"])
            if c["category"] not in insight.target_categories:
                insight.target_categories.append(c["category"])

        # 2. Traverse OWL/RDFS relationships via SPARQL for each matched concern
        seen_docs: set[str] = set()
        seen_res: set[str] = set()
        seen_ref: set[str] = set()
        seen_help: set[str] = set()
        seen_rel: set[str] = set()
        seen_exp: set[str] = set()

        for c in matched:
            cid = c["id"]
            # Query expansion terms
            for term in c["expansion"]:
                if term.lower() not in seen_exp:
                    seen_exp.add(term.lower())
                    insight.query_expansion_terms.append(term)

            # SPARQL: supportedBy -> GuidanceDocument
            q_docs = f"""
            PREFIX nb: <{NB_NS}>
            SELECT ?doc ?title ?code ?file ?cat WHERE {{
                nb:{cid} nb:supportedBy ?doc .
                ?doc nb:resourceTitle ?title ;
                     nb:sourceDocument ?code ;
                     nb:sourceFile ?file ;
                     nb:applicableConcern ?cat .
            }}
            """
            insight.sparql_queries_executed.append(f"supportedBy(nb:{cid})")
            for row in self.graph.query(q_docs):
                code = str(row.code)
                if code not in seen_docs:
                    seen_docs.add(code)
                    insight.recommended_docs.append({
                        "id": self._local_name(row.doc),
                        "title": str(row.title),
                        "doc_code": code,
                        "source_file": str(row.file),
                        "category": str(row.cat),
                    })
                    if str(row.file) not in insight.target_source_files:
                        insight.target_source_files.append(str(row.file))

            # SPARQL: recommendsResource -> SupportResource (incl. subclasses)
            q_res = f"""
            PREFIX nb: <{NB_NS}>
            PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
            SELECT ?res ?cls ?title ?desc ?src ?sim WHERE {{
                nb:{cid} nb:recommendsResource ?res .
                ?res rdf:type ?cls ;
                     nb:resourceTitle ?title ;
                     nb:description ?desc ;
                     nb:sourceDocument ?src ;
                     nb:isSimulated ?sim .
            }}
            """
            insight.sparql_queries_executed.append(f"recommendsResource(nb:{cid})")
            for row in self.graph.query(q_res):
                rid = self._local_name(row.res)
                if rid not in seen_res:
                    seen_res.add(rid)
                    insight.recommended_resources.append({
                        "id": rid,
                        "class_name": self._local_name(row.cls),
                        "title": str(row.title),
                        "description": str(row.desc),
                        "source_doc": str(row.src),
                        "is_simulated": bool(row.sim),
                    })

            # SPARQL: requiresReferral -> ReferralService
            q_ref = f"""
            PREFIX nb: <{NB_NS}>
            SELECT ?ref ?title ?elig ?contact ?hours ?src ?sim WHERE {{
                nb:{cid} nb:requiresReferral ?ref .
                ?ref nb:resourceTitle ?title ;
                     nb:eligibility ?elig ;
                     nb:contactInfo ?contact ;
                     nb:hoursOfOperation ?hours ;
                     nb:sourceDocument ?src ;
                     nb:isSimulated ?sim .
            }}
            """
            insight.sparql_queries_executed.append(f"requiresReferral(nb:{cid})")
            for row in self.graph.query(q_ref):
                ref_id = self._local_name(row.ref)
                if ref_id not in seen_ref:
                    seen_ref.add(ref_id)
                    insight.required_referrals.append({
                        "id": ref_id,
                        "title": str(row.title),
                        "eligibility": str(row.elig),
                        "contact": str(row.contact),
                        "hours": str(row.hours),
                        "source_doc": str(row.src),
                        "is_simulated": bool(row.sim),
                    })

            # SPARQL: escalatesTo -> EmergencyHelpline
            q_help = f"""
            PREFIX nb: <{NB_NS}>
            SELECT ?h ?title ?contact ?hours WHERE {{
                nb:{cid} nb:escalatesTo ?h .
                ?h nb:resourceTitle ?title ;
                   nb:contactInfo ?contact ;
                   nb:hoursOfOperation ?hours .
            }}
            """
            for row in self.graph.query(q_help):
                hid = self._local_name(row.h)
                if hid not in seen_help:
                    seen_help.add(hid)
                    insight.emergency_helplines.append({
                        "id": hid,
                        "title": str(row.title),
                        "contact": str(row.contact),
                        "hours": str(row.hours),
                    })

            # SPARQL: relatedTo (symmetric) -> related StudentConcerns
            q_rel = f"""
            PREFIX nb: <{NB_NS}>
            SELECT ?rel ?title WHERE {{
                {{ nb:{cid} nb:relatedTo ?rel . }}
                UNION
                {{ ?rel nb:relatedTo nb:{cid} . }}
                ?rel nb:resourceTitle ?title .
            }}
            """
            for row in self.graph.query(q_rel):
                title = str(row.title)
                if title not in seen_rel and all(title != m["title"] for m in insight.matched_concerns):
                    seen_rel.add(title)
                    insight.related_concerns.append(title)

        return insight

    def get_graph_edges(self) -> list[tuple[str, str, str]]:
        """Return simplified (source, predicate, target) tuples for visualisation."""
        keep_preds = {"subClassOf", "supportedBy", "recommendsResource", "requiresReferral", "escalatesTo", "relatedTo"}
        edges: list[tuple[str, str, str]] = []
        for s, p, o in self.graph:
            pred = self._local_name(p)
            if pred in keep_preds:
                src = self._local_name(s)
                tgt = self._local_name(o)
                if tgt not in ("Thing", "Resource"):
                    edges.append((src, pred, tgt))
        return edges
