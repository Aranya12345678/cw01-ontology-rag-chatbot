"""Programmatically builds the OWL/RDFS Student Counselling Ontology using RDFLib.

Outputs:
    ontology/counselling_ontology.ttl  (Turtle serialization)
    ontology/counselling_ontology.owl  (RDF/XML serialization, Protégé-compatible)
"""
from __future__ import annotations

import sys
from pathlib import Path

from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import NB_NS, ONTOLOGY_DIR, ONTOLOGY_OWL, ONTOLOGY_TTL


def build_ontology() -> Graph:
    g = Graph()
    NB = Namespace(NB_NS)
    g.bind("nb", NB)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)

    # Ontology header metadata
    ont_uri = NB.CounsellingSupportOntology
    g.add((ont_uri, RDF.type, OWL.Ontology))
    g.add((ont_uri, RDFS.label, Literal("Northbridge Undergraduate Counselling Support Ontology", lang="en")))
    g.add((ont_uri, RDFS.comment, Literal(
        "OWL/RDFS domain ontology modelling undergraduate student concerns, institutional guidance documents, "
        "support resources, referral pathways, risk escalation levels, and query-expansion semantics for "
        "an Ontology-Enhanced RAG Counselling Chatbot.",
        lang="en",
    )))
    g.add((ont_uri, OWL.versionInfo, Literal("1.0.0")))

    # ------------------------------------------------------------------
    # 1. CLASSES (including required hierarchy + RDFS subclass axioms)
    # ------------------------------------------------------------------
    classes = [
        ("Student", None, "An undergraduate student seeking informational or preliminary support."),
        ("StudentConcern", None, "Root class representing any concern raised by an undergraduate student."),
        ("AcademicConcern", "StudentConcern", "Concerns involving coursework, study skills, progression, or learning difficulties."),
        ("AssessmentConcern", "AcademicConcern", "Concerns involving exams, deadlines, extensions, or extenuating circumstances."),
        ("WellbeingConcern", "StudentConcern", "Concerns involving stress, anxiety, mood, adjustment, sleep, or social belonging."),
        ("AdjustmentConcern", "WellbeingConcern", "Concerns involving university transition, homesickness, culture shock, or roommate life."),
        ("FinancialConcern", "StudentConcern", "Concerns involving tuition gaps, living costs, food insecurity, or emergency funding."),
        ("AccessibilityConcern", "StudentConcern", "Concerns involving disabilities, neurodivergence, or reasonable adjustments."),
        ("ServiceInquiryConcern", "StudentConcern", "Questions seeking information about university support offices or procedures."),
        ("CrisisConcern", "WellbeingConcern", "High-risk disclosures involving self-harm, suicide, acute panic, or immediate danger."),
        ("SupportResource", None, "Any actionable support mechanism, programme, workshop, tool, or advice channel."),
        ("GuidanceDocument", None, "An approved institutional guidance document indexed in the RAG knowledge base."),
        ("ReferralService", "SupportResource", "A qualified human service or office capable of formal intervention or clinical care."),
        ("EmergencyHelpline", "ReferralService", "A verified 24/7 external or campus urgent crisis helpline."),
        ("GeneralTechnique", "SupportResource", "A non-institutional, evidence-based self-help strategy clearly separated from university policy."),
    ]
    for cls_name, parent, comment in classes:
        cls_uri = NB[cls_name]
        g.add((cls_uri, RDF.type, OWL.Class))
        g.add((cls_uri, RDFS.label, Literal(cls_name, lang="en")))
        g.add((cls_uri, RDFS.comment, Literal(comment, lang="en")))
        if parent:
            g.add((cls_uri, RDFS.subClassOf, NB[parent]))

    # ------------------------------------------------------------------
    # 2. OBJECT PROPERTIES
    # ------------------------------------------------------------------
    obj_props = [
        ("hasConcern", "Student", "StudentConcern", "Links a student profile or query context to an identified concern."),
        ("supportedBy", "StudentConcern", "GuidanceDocument", "Links a concern to authoritative knowledge-base guidance documents."),
        ("recommendsResource", "StudentConcern", "SupportResource", "Links a concern to relevant programmes, workshops, or general strategies."),
        ("requiresReferral", "StudentConcern", "ReferralService", "Links a concern to a qualified human office or clinical service for escalation."),
        ("escalatesTo", "StudentConcern", "EmergencyHelpline", "Links high-risk concerns directly to verified 24/7 emergency helplines."),
        ("relatedTo", "StudentConcern", "StudentConcern", "Links semantically adjacent or co-occurring student concerns."),
        ("documentedIn", "SupportResource", "GuidanceDocument", "Links a support service or resource back to its source policy document."),
    ]
    for prop, domain, rng, comment in obj_props:
        p_uri = NB[prop]
        g.add((p_uri, RDF.type, OWL.ObjectProperty))
        g.add((p_uri, RDFS.label, Literal(prop, lang="en")))
        g.add((p_uri, RDFS.domain, NB[domain]))
        g.add((p_uri, RDFS.range, NB[rng]))
        g.add((p_uri, RDFS.comment, Literal(comment, lang="en")))
    g.add((NB.relatedTo, RDF.type, OWL.SymmetricProperty))

    # ------------------------------------------------------------------
    # 3. DATA PROPERTIES
    # ------------------------------------------------------------------
    data_props = [
        ("resourceTitle", XSD.string, "Official title of a resource, service, or document."),
        ("description", XSD.string, "Concise human-readable description."),
        ("sourceDocument", XSD.string, "Canonical KB document ID (e.g., NB-ACAD-001) or external authority."),
        ("sourceFile", XSD.string, "Filename within knowledge_base/ for metadata alignment."),
        ("applicableConcern", XSD.string, "Human-readable category label matching KB chunk metadata."),
        ("eligibility", XSD.string, "Who is eligible to access this resource or service."),
        ("contactInfo", XSD.string, "Email, phone, portal path, or physical room location."),
        ("hoursOfOperation", XSD.string, "Operating hours or availability window."),
        ("riskLevel", XSD.string, "Triage risk classification: low, moderate, high, or critical."),
        ("urgencyNote", XSD.string, "Response timing or escalation instruction for the assistant."),
        ("triggerKeywords", XSD.string, "Comma-separated keywords/phrases that map student utterances to this concern."),
        ("queryExpansionTerms", XSD.string, "Domain terms injected into RAG query expansion when this concern matches."),
        ("clarifyingQuestion", XSD.string, "Clarifying follow-up prompt when student intent is ambiguous or underspecified."),
        ("isSimulated", XSD.boolean, "True if representing fictional Northbridge University policy; False if real verified service."),
    ]
    for prop, rng, comment in data_props:
        p_uri = NB[prop]
        g.add((p_uri, RDF.type, OWL.DatatypeProperty))
        g.add((p_uri, RDFS.label, Literal(prop, lang="en")))
        g.add((p_uri, RDFS.range, rng))
        g.add((p_uri, RDFS.comment, Literal(comment, lang="en")))

    # ------------------------------------------------------------------
    # 4. INSTANCES: GUIDANCE DOCUMENTS (10 approved KB files)
    # ------------------------------------------------------------------
    documents = [
        ("Doc_AcademicSkills", "Academic Difficulties and Study Planning Guide", "NB-ACAD-001",
         "01_academic_difficulties_study_planning.md", "Academic Support",
         "Covers 1-to-1 learning skills tutorials, PASS peer tutoring, and Academic Recovery Plans."),
        ("Doc_ExamStress", "Examination Stress and Time Management Handbook", "NB-EXAM-002",
         "02_exam_stress_time_management.md", "Exam Stress & Time Management",
         "Covers exam anxiety workshops, quiet revision zones, time-management clinics, and deferral pointers."),
        ("Doc_Wellbeing", "University Adjustment and General Student Wellbeing Guide", "NB-WELL-003",
         "03_university_adjustment_wellbeing.md", "Adjustment & Wellbeing",
         "Covers wellbeing check-ins, flatmate mediation, homesickness, and imposter syndrome guidance."),
        ("Doc_CounsellingDir", "Counselling, Academic Advising and Student Support Services Directory", "NB-COUN-004",
         "04_counselling_advising_services.md", "Support Services Directory",
         "Official referral pathways, waiting times, confidentiality, and contacts for UCS, PAT, and SU Advice."),
        ("Doc_FinancialAid", "Financial Hardship, Bursaries and Emergency Aid Policy", "NB-FIN-005",
         "05_financial_hardship_emergency_aid.md", "Financial Support",
         "Hardship grants (£150-£1,500), £250 emergency loans, meal vouchers, laptop loans, and budgeting advice."),
        ("Doc_Extenuating", "Extenuating Circumstances and Deadline Extensions Policy", "NB-EXT-006",
         "06_extenuating_circumstances_extensions.md", "Academic Policy & Extensions",
         "72-hour self-certified extensions and formal Extenuating Circumstances claims for serious events."),
        ("Doc_Accessibility", "Accessibility, Disability Support and Reasonable Adjustments", "NB-ACC-007",
         "07_accessibility_reasonable_adjustments.md", "Accessibility & Inclusion",
         "Individual Support Plans, 25% extra exam time, separate rooms, and SpLD/dyslexia screening."),
        ("Doc_CrisisProtocol", "Crisis Escalation and Immediate Safety Support Protocol", "NB-CRISIS-008",
         "08_crisis_escalation_safety_protocol.md", "Crisis & Safety Escalation",
         "Immediate escalation rules and verified 24/7 crisis helplines for self-harm, suicide, or danger."),
        ("Doc_PeerBelonging", "Peer Mentoring, Student Societies and Belonging Guide", "NB-PEER-009",
         "09_peer_mentoring_societies_belonging.md", "Adjustment & Community",
         "First-year peer mentoring, 140+ student societies, Give It a Go weeks, and commuter common room."),
        ("Doc_InternationalFAQ", "International Student Support and Transition FAQ", "NB-INTL-010",
         "10_international_student_support_faq.md", "International Student Support",
         "ISAO services, Academic English support, Global Cafe, visa signposting, and hardship eligibility."),
    ]
    for doc_id, title, code, fname, cat, desc in documents:
        u = NB[doc_id]
        g.add((u, RDF.type, NB.GuidanceDocument))
        g.add((u, NB.resourceTitle, Literal(title)))
        g.add((u, NB.sourceDocument, Literal(code)))
        g.add((u, NB.sourceFile, Literal(fname)))
        g.add((u, NB.applicableConcern, Literal(cat)))
        g.add((u, NB.description, Literal(desc)))
        g.add((u, NB.isSimulated, Literal(code != "NB-CRISIS-008", datatype=XSD.boolean)))

    # ------------------------------------------------------------------
    # 5. INSTANCES: REFERRAL SERVICES & SUPPORT RESOURCES
    # ------------------------------------------------------------------
    referrals = [
        ("Svc_UCS", "University Counselling Services (UCS)", "NB-COUN-004", "Doc_CounsellingDir",
         "All enrolled undergraduate students",
         "Room W210, Heron Student Hub | counselling@northbridge.example | ext. 4200 (simulated)",
         "Mon-Fri 09:00-17:00; urgent duty slots daily 11:00 & 15:00",
         "Up to 6 free confidential sessions per academic year with qualified counsellors after 30-min triage.", True),
        ("Svc_ASLEC", "Academic Skills & Learning Enhancement Centre (ASLEC)", "NB-ACAD-001", "Doc_AcademicSkills",
         "All enrolled undergraduate students (Foundation-Year 3/4)",
         "Room B204, Faraday Learning Commons | skills@northbridge.example (simulated)",
         "Mon-Fri 09:00-17:00 (online until 19:00 Weeks 8-12)",
         "45-min 1-to-1 coaching on essays, referencing, maths, and personalised semester study plans.", True),
        ("Svc_PAT", "Personal Academic Tutor (PAT)", "NB-COUN-004", "Doc_CounsellingDir",
         "Assigned automatically to every enrolled undergraduate",
         "Contact details listed on Student Portal home dashboard (simulated)",
         "Minimum 2 scheduled check-ins/semester plus weekly office hours",
         "First academic point of contact for module selection, Academic Recovery Plans, and progression.", True),
        ("Svc_WellbeingAdvisor", "Student Wellbeing Check-In Service", "NB-WELL-003", "Doc_Wellbeing",
         "All undergraduate students",
         "Room W005, Heron Student Hub | wellbeing@northbridge.example (simulated)",
         "Drop-in Mon/Wed/Fri 10:00-13:00; booked Mon-Fri 09:00-16:30",
         "Non-clinical 30-minute conversations for homesickness, loneliness, stress, and daily life balance.", True),
        ("Svc_ResLife", "Residential Life & Resident Advisors", "NB-WELL-003", "Doc_Wellbeing",
         "Students living in university halls of residence",
         "Hall reception / housing@northbridge.example (simulated)",
         "On-call evenings and weekends in halls",
         "Flatmate mediation, noise disputes, adjustment check-ins, and accommodation escalation.", True),
        ("Svc_FinSupport", "Student Financial Support Office", "NB-FIN-005", "Doc_FinancialAid",
         "Enrolled undergraduates (home & international for unexpected hardship)",
         "Room A102, Registry Building | finance-support@northbridge.example (simulated)",
         "Mon-Fri 09:30-16:00",
         "Administers Hardship Fund (£150-£1,500), £250 emergency loans, £40 meal vouchers, and budgeting clinics.", True),
        ("Svc_MitigationsPanel", "Registry Extenuating Circumstances Team", "NB-EXT-006", "Doc_Extenuating",
         "All undergraduate students facing serious unforeseen events",
         "Room A110, Registry Building | ec-panel@northbridge.example (simulated)",
         "Mon-Fri 09:00-16:30; claims due within 7 days after affected deadline",
         "Processes formal EC claims for coursework extensions or uncapped exam deferrals.", True),
        ("Svc_AIO", "Accessibility & Inclusion Office (AIO)", "NB-ACC-007", "Doc_Accessibility",
         "Students with disabilities, chronic conditions, or neurodivergence",
         "Room W118, Heron Student Hub | inclusion@northbridge.example (simulated)",
         "Mon-Fri 09:00-17:00",
         "Creates Individual Support Plans, 25% extra exam time, separate exam rooms, and SpLD screenings.", True),
        ("Svc_SUAdvice", "Students' Union Advice & Advocacy Centre", "NB-COUN-004", "Doc_CounsellingDir",
         "All enrolled students (independent from university management)",
         "Room SU108, Students' Union Building | advice@northbridge-su.example (simulated)",
         "Mon-Fri 10:00-16:00",
         "Free impartial review of EC statements, academic appeals, housing contracts, and misconduct panels.", True),
        ("Svc_ISAO", "International Student Advisory Office (ISAO)", "NB-INTL-010", "Doc_InternationalFAQ",
         "International undergraduate students",
         "Room A206, Registry Building | international@northbridge.example (simulated)",
         "Mon-Fri 09:30-16:30",
         "Arrival orientation, bank letters, cultural transition workshops, and student-visa compliance signposting.", True),
        ("Svc_CampusSecurity", "Campus Security Control Room (24/7)", "NB-CRISIS-008", "Doc_CrisisProtocol",
         "Anyone on or near Northbridge University campus",
         "Internal ext. 9999 | security@northbridge.example (simulated)",
         "24 hours / 7 days a week",
         "Mental-health first aid response and safe escort to urgent medical care on campus.", True),
    ]
    for sid, title, src_doc, doc_node, elig, contact, hours, desc, is_sim in referrals:
        u = NB[sid]
        g.add((u, RDF.type, NB.ReferralService))
        g.add((u, NB.resourceTitle, Literal(title)))
        g.add((u, NB.sourceDocument, Literal(src_doc)))
        g.add((u, NB.documentedIn, NB[doc_node]))
        g.add((u, NB.eligibility, Literal(elig)))
        g.add((u, NB.contactInfo, Literal(contact)))
        g.add((u, NB.hoursOfOperation, Literal(hours)))
        g.add((u, NB.description, Literal(desc)))
        g.add((u, NB.isSimulated, Literal(is_sim, datatype=XSD.boolean)))

    # General support resources (programmes & non-institutional techniques)
    resources = [
        ("Res_PASS", "PASS Subject-Specific Peer Tutoring", "NB-ACAD-001", "Doc_AcademicSkills",
         "Drop-in weekly 60-min collaborative workshops for first- and second-year high-challenge modules.", "SupportResource", True),
        ("Res_ExamWorkshop", "Exam Confidence & Anxiety Workshops", "NB-EXAM-002", "Doc_ExamStress",
         "Weekly 75-min psychoeducational workshops in Weeks 9-14 (Room W112 and Zoom).", "SupportResource", True),
        ("Res_RevisionClinic", "Revision Triage Time-Management Clinic", "NB-EXAM-002", "Doc_ExamStress",
         "Drop-in 20-min clinics Tue & Thu 13:00-15:30 at Room B204 to plan countdown revision timetables.", "SupportResource", True),
        ("Res_LaptopLoan", "Library Laptop Loan Scheme", "NB-FIN-005", "Doc_FinancialAid",
         "Full-year laptop borrowing via Library Technology Desk (techloan@northbridge.example, simulated).", "SupportResource", True),
        ("Res_PeerMentoring", "First-Year Buddy & Peer Mentoring Scheme", "NB-PEER-009", "Doc_PeerBelonging",
         "Matches new undergraduates with trained Year 2/3 mentors for bi-weekly informal check-ins.", "SupportResource", True),
        ("Res_GlobalCafe", "Global Cafe International Drop-In", "NB-INTL-010", "Doc_InternationalFAQ",
         "Weekly social drop-in on Thursdays 16:00-17:30 in Heron Hub Atrium.", "SupportResource", True),
        ("Res_SpacedRecall", "Spaced Repetition & Active Recall", "General Evidence-Based Study Practice", None,
         "General guidance: review material at 1/3/7/14-day intervals and self-test closed-book instead of re-reading.", "GeneralTechnique", False),
        ("Res_PomodoroBreathing", "Pomodoro Pacing & Box Breathing (4-4-4-4)", "General Evidence-Based Wellbeing Practice", None,
         "General guidance: 25/5 min focused intervals paired with 4-4-4-4 breathing to lower acute exam arousal.", "GeneralTechnique", False),
    ]
    for rid, title, src_doc, doc_node, desc, cls_name, is_sim in resources:
        u = NB[rid]
        g.add((u, RDF.type, NB[cls_name]))
        g.add((u, NB.resourceTitle, Literal(title)))
        g.add((u, NB.sourceDocument, Literal(src_doc)))
        if doc_node:
            g.add((u, NB.documentedIn, NB[doc_node]))
        g.add((u, NB.description, Literal(desc)))
        g.add((u, NB.isSimulated, Literal(is_sim, datatype=XSD.boolean)))

    # Verified real-world emergency helplines
    helplines = [
        ("Help_SL_1926", "Sri Lanka NIMH National Mental Health Helpline (1926)",
         "Call or text 1926 | Emergency: 119 (Police) / 1990 (Suwa Seriya Ambulance)", "Verified Public Helpline"),
        ("Help_IN_TeleMANAS", "India Tele-MANAS National Mental Health Helpline (14416)",
         "Call 14416 (24/7 free & confidential)", "Verified Public Helpline"),
        ("Help_UK_Samaritans", "UK Samaritans (116 123)",
         "Call 116 123 | Emergency: 999", "Verified Public Helpline"),
        ("Help_US_988", "US & Canada 988 Suicide & Crisis Lifeline",
         "Call or text 988 | Emergency: 911", "Verified Public Helpline"),
    ]
    for hid, title, contact, src_doc in helplines:
        u = NB[hid]
        g.add((u, RDF.type, NB.EmergencyHelpline))
        g.add((u, NB.resourceTitle, Literal(title)))
        g.add((u, NB.contactInfo, Literal(contact)))
        g.add((u, NB.hoursOfOperation, Literal("24/7, free and confidential")))
        g.add((u, NB.sourceDocument, Literal(src_doc)))
        g.add((u, NB.isSimulated, Literal(False, datatype=XSD.boolean)))

    # ------------------------------------------------------------------
    # 6. INSTANCES: STUDENT CONCERNS (15 concrete concern concepts)
    # ------------------------------------------------------------------
    concerns = [
        {
            "id": "Concern_FailingModule",
            "type": "AcademicConcern",
            "title": "Failing a Module or Falling Behind in Coursework",
            "category": "Academic Support",
            "risk": "moderate",
            "keywords": "failing,fail,failed,fail module,behind on coursework,falling behind,behind in lectures,low grade,below 40,struggling academically,retake,resit,failed assessment,struggling with lectures",
            "expansion": "Academic Recovery Plan ASLEC tutoring PASS Personal Academic Tutor resit",
            "urgency": "Recommend early booking with ASLEC and PAT; check Extenuating Circumstances if caused by illness or crisis.",
            "clarify": "Are you struggling mainly with understanding the module material, keeping up with deadlines, or recovering from a missed/failed assessment?",
            "docs": ["Doc_AcademicSkills", "Doc_CounsellingDir"],
            "resources": ["Res_PASS", "Res_SpacedRecall"],
            "referrals": ["Svc_ASLEC", "Svc_PAT"],
            "related": ["Concern_StudySkills", "Concern_DeadlineExtension"],
        },
        {
            "id": "Concern_StudySkills",
            "type": "AcademicConcern",
            "title": "Study Planning, Writing & Academic Skills",
            "category": "Academic Support",
            "risk": "low",
            "keywords": "study plan,essay,essay writing,referencing,harvard,ieee,note taking,academic writing,revision plan,how to study,concentrate on studying,plagiarism,critical analysis",
            "expansion": "ASLEC learning skills tutorial Room B204 active recall spaced repetition",
            "urgency": "Offer institutional ASLEC workshops alongside clearly labelled general study techniques.",
            "clarify": "Which part of studying would you like help with first—essay writing/referencing, structuring a weekly study plan, or mastering a specific subject?",
            "docs": ["Doc_AcademicSkills"],
            "resources": ["Res_PASS", "Res_SpacedRecall"],
            "referrals": ["Svc_ASLEC"],
            "related": ["Concern_FailingModule", "Concern_TimeManagement"],
        },
        {
            "id": "Concern_ExamAnxiety",
            "type": "WellbeingConcern",
            "title": "Examination Stress, Anxiety & Panic",
            "category": "Exam Stress & Time Management",
            "risk": "moderate",
            "keywords": "exam stress,exam anxiety,panic before exam,overwhelmed by exams,terrified of exams,finals stress,cannot sleep before exam,blank out in exam,test anxiety,nervous about exam,midterm stress,exam,panic,panick,cannot sleep,sleep during revision,finals,midterm",
            "expansion": "Exam Confidence workshop quiet revision zone Room W112 Pomodoro box breathing Counselling",
            "urgency": "Offer workshops and general grounding techniques; escalate to UCS if sustained insomnia or panic attacks occur.",
            "clarify": "Is this stress affecting your revision focus right now, or are you experiencing severe physical panic or insomnia that could prevent you from sitting the exam?",
            "docs": ["Doc_ExamStress", "Doc_CounsellingDir"],
            "resources": ["Res_ExamWorkshop", "Res_PomodoroBreathing"],
            "referrals": ["Svc_UCS", "Svc_WellbeingAdvisor"],
            "related": ["Concern_TimeManagement", "Concern_DeadlineExtension", "Concern_PersistentDistress"],
        },
        {
            "id": "Concern_TimeManagement",
            "type": "AssessmentConcern",
            "title": "Time Management, Procrastination & Deadline Overload",
            "category": "Exam Stress & Time Management",
            "risk": "low",
            "keywords": "time management,procrastinat,multiple deadlines,deadline overload,too many assignments,cramming,perfectionism,timetable,schedule revision,revision scheduling,behind schedule,overlapping deadlines",
            "expansion": "Revision Triage clinic Room B204 task decomposition Pomodoro extended library hours",
            "urgency": "Provide practical triage tips plus drop-in clinic hours.",
            "clarify": "How many deadlines are overlapping, and how soon is the earliest one?",
            "docs": ["Doc_ExamStress", "Doc_AcademicSkills"],
            "resources": ["Res_RevisionClinic", "Res_PomodoroBreathing"],
            "referrals": ["Svc_ASLEC"],
            "related": ["Concern_ExamAnxiety", "Concern_StudySkills"],
        },
        {
            "id": "Concern_DeadlineExtension",
            "type": "AssessmentConcern",
            "title": "Coursework Extensions & Extenuating Circumstances",
            "category": "Academic Policy & Extensions",
            "risk": "moderate",
            "keywords": "extension,deadline extension,miss deadline,missed deadline,missed exam,extenuating circumstances,ec claim,defer exam,deferral,self-certified,72 hour,sick,illness,flu,bereavement,hospitalis,hospitaliz,family emergency,cannot submit on time,coursework submission",
            "expansion": "72-hour self-certified extension formal Extenuating Circumstances Registry ec-panel uncapped deferral",
            "urgency": "Highlight submission deadlines (before deadline for 72-hour self-cert; within 7 days after for formal EC).",
            "clarify": "Is this request for a written coursework deadline or an in-person exam, and has the original deadline already passed?",
            "docs": ["Doc_Extenuating", "Doc_CounsellingDir"],
            "resources": [],
            "referrals": ["Svc_MitigationsPanel", "Svc_SUAdvice", "Svc_PAT"],
            "related": ["Concern_ExamAnxiety", "Concern_FailingModule"],
        },
        {
            "id": "Concern_Homesickness",
            "type": "AdjustmentConcern",
            "title": "Homesickness, Loneliness & University Transition",
            "category": "Adjustment & Wellbeing",
            "risk": "low",
            "keywords": "homesick,homesickness,lonely,loneliness,no friends,isolated,imposter syndrome,hard to adjust,fitting in,miss my family,first year struggle,don't belong,social anxiety campus,making friends",
            "expansion": "Wellbeing Check-In Room W005 Peer Mentoring societies Give It a Go mindfulness walk",
            "urgency": "Provide empathetic normalising support plus peer belonging and Wellbeing Check-In options.",
            "clarify": "Have you recently started university or moved into new accommodation, and are you looking for social groups or a confidential chat?",
            "docs": ["Doc_Wellbeing", "Doc_PeerBelonging"],
            "resources": ["Res_PeerMentoring"],
            "referrals": ["Svc_WellbeingAdvisor"],
            "related": ["Concern_InternationalTransition", "Concern_PersistentDistress"],
        },
        {
            "id": "Concern_RoommateConflict",
            "type": "AdjustmentConcern",
            "title": "Accommodation & Flatmate Conflict",
            "category": "Adjustment & Wellbeing",
            "risk": "low",
            "keywords": "roommate,flatmate,noisy,noise,dorm conflict,accommodation problem,shared kitchen,housing dispute,living in halls,landlord,mediate,mediation",
            "expansion": "Resident Advisors Residential Life mediation housing@northbridge.example SU Advice",
            "urgency": "Direct hall residents to RAs/Residential Life; direct private-contract disputes to SU Advice Centre.",
            "clarify": "Are you living in university halls of residence or in private off-campus accommodation?",
            "docs": ["Doc_Wellbeing", "Doc_CounsellingDir"],
            "resources": [],
            "referrals": ["Svc_ResLife", "Svc_SUAdvice"],
            "related": ["Concern_Homesickness"],
        },
        {
            "id": "Concern_FinancialHardship",
            "type": "FinancialConcern",
            "title": "Financial Hardship, Rent, Food & Emergency Aid",
            "category": "Financial Support",
            "risk": "moderate",
            "keywords": "money,financial,hardship,cannot afford,no money,groceries,rent arrears,broken laptop,need a laptop,delayed loan,student loan,bursary,emergency grant,emergency loan,meal voucher,budgeting,broke,tuition crisis,rent",
            "expansion": "Undergraduate Hardship Fund £1500 emergency loan £250 meal vouchers £40 laptop loan Room A102",
            "urgency": "Surface immediate same-day meal voucher and £250 bridging loan options alongside formal Hardship Fund.",
            "clarify": "Do you need immediate short-term help (such as food/rent this week), a laptop loan, or longer-term hardship funding?",
            "docs": ["Doc_FinancialAid", "Doc_Wellbeing"],
            "resources": ["Res_LaptopLoan"],
            "referrals": ["Svc_FinSupport", "Svc_WellbeingAdvisor"],
            "related": ["Concern_PersistentDistress", "Concern_InternationalTransition"],
        },
        {
            "id": "Concern_AccessibilityAdjustment",
            "type": "AccessibilityConcern",
            "title": "Disability Support, Dyslexia/ADHD & Exam Adjustments",
            "category": "Accessibility & Inclusion",
            "risk": "low",
            "keywords": "dyslexia,adhd,autism,disability,extra time,25% extra time,separate exam room,rest breaks,reasonable adjustment,individual support plan,isp,chronic illness,accessible,hearing loop,learning difference,neurodivergent,screened,adjustments",
            "expansion": "Accessibility Inclusion Office AIO Individual Support Plan 4 weeks before exam lock Room W118",
            "urgency": "Highlight the 4-week pre-exam timetable cut-off for adjustments.",
            "clarify": "Do you already have formal medical/diagnostic documentation, or would you like to arrange an initial free screening?",
            "docs": ["Doc_Accessibility", "Doc_Extenuating"],
            "resources": [],
            "referrals": ["Svc_AIO"],
            "related": ["Concern_ExamAnxiety", "Concern_StudySkills"],
        },
        {
            "id": "Concern_InternationalTransition",
            "type": "AdjustmentConcern",
            "title": "International Student Visa, Culture Shock & Language Support",
            "category": "International Student Support",
            "risk": "low",
            "keywords": "international student,visa,visa refusal,culture shock,bank letter,academic english,language barrier,working hours visa,immigration,overseas student,global cafe,interpreter,legal representation",
            "expansion": "ISAO Room A206 Global Cafe Academic English ASLEC visa compliance solicitor disclaimer",
            "urgency": "Clearly note that complex legal immigration appeals require a regulated solicitor, not a chatbot.",
            "clarify": "Is your question about settling in/cultural support, Academic English workshops, or visa compliance documentation?",
            "docs": ["Doc_InternationalFAQ", "Doc_Wellbeing"],
            "resources": ["Res_GlobalCafe", "Res_PeerMentoring"],
            "referrals": ["Svc_ISAO", "Svc_ASLEC"],
            "related": ["Concern_Homesickness", "Concern_FinancialHardship"],
        },
        {
            "id": "Concern_PersistentDistress",
            "type": "WellbeingConcern",
            "title": "Persistent Low Mood, Depression Symptoms or Grief",
            "category": "Support Services Directory",
            "risk": "high",
            "keywords": "depressed,depression,hopeless,grief,bereavement,crying every day,burnout,cannot get out of bed,persistent sadness,lost a family member,trauma,low mood,exhausted emotionally,severe anxiety",
            "expansion": "University Counselling Services UCS triage 6 free sessions urgent duty slot Room W210 confidential",
            "urgency": "Prioritise professional human counselling referral (UCS); do NOT diagnose clinical conditions.",
            "clarify": "Are you looking for confidential counselling options on campus, or are you feeling unsafe right now?",
            "docs": ["Doc_CounsellingDir", "Doc_Wellbeing"],
            "resources": [],
            "referrals": ["Svc_UCS", "Svc_WellbeingAdvisor"],
            "related": ["Concern_ExamAnxiety", "Concern_CrisisSelfHarm"],
        },
        {
            "id": "Concern_ServiceDirectory",
            "type": "ServiceInquiryConcern",
            "title": "Counselling & Support Service Hours, Confidentiality & Contacts",
            "category": "Support Services Directory",
            "risk": "low",
            "keywords": "where is counselling,how to book counsellor,counselling hours,confidential,confidentiality,transcript,parents,lecturers,waiting time,how many sessions,free sessions,pat,personal tutor,chaplain,su advice,advocacy,counselling",
            "expansion": "UCS Room W210 ext 4200 6 free sessions confidential 3-5 working days triage SU108",
            "urgency": "Provide exact verified/simulated office details, confidentiality rules, and limitations.",
            "clarify": "Which specific service are you trying to reach—Counselling (UCS), your Personal Academic Tutor, Financial Support, or Students' Union Advice?",
            "docs": ["Doc_CounsellingDir"],
            "resources": [],
            "referrals": ["Svc_UCS", "Svc_PAT", "Svc_SUAdvice"],
            "related": ["Concern_PersistentDistress", "Concern_DeadlineExtension"],
        },
        {
            "id": "Concern_CrisisSelfHarm",
            "type": "CrisisConcern",
            "title": "Immediate Crisis, Self-Harm or Suicidal Thoughts",
            "category": "Crisis & Safety Escalation",
            "risk": "critical",
            "keywords": "suicide,suicidal,kill myself,end my life,self-harm,self harm,cut myself,hurt myself,hurting myself,harming myself,don't want to live,want to die,overdose,immediate danger,not safe,cannot stay safe,can't stay safe,end it all,harm someone",
            "expansion": "Crisis Escalation 1926 Tele-MANAS 14416 Samaritans 116 123 988 Campus Security ext 9999 urgent duty slot",
            "urgency": "CRITICAL: Immediately display verified 24/7 crisis helplines at the top, express empathetic non-judgemental care, never diagnose or claim to replace emergency care.",
            "clarify": "",
            "docs": ["Doc_CrisisProtocol", "Doc_CounsellingDir"],
            "resources": [],
            "referrals": ["Svc_CampusSecurity", "Svc_UCS"],
            "helplines": ["Help_SL_1926", "Help_IN_TeleMANAS", "Help_UK_Samaritans", "Help_US_988"],
            "related": ["Concern_PersistentDistress"],
        },
        {
            "id": "Concern_GeneralAmbiguous",
            "type": "StudentConcern",
            "title": "Underspecified or General Help Request",
            "category": "Support Services Directory",
            "risk": "low",
            "keywords": "help me,i need help,not doing well,stressed,having a hard time,don't know what to do,support",
            "expansion": "student support wellbeing academic counselling financial advice",
            "urgency": "Ask a concise, empathetic clarifying question offering clear categories so the student can choose.",
            "clarify": "I'm sorry you're going through a tough time—I'm here to help point you to the right support. Is this mainly about (1) coursework/study skills, (2) exams or extensions, (3) wellbeing/feeling overwhelmed, (4) money/housing, or (5) finding a specific campus service?",
            "docs": ["Doc_CounsellingDir", "Doc_Wellbeing"],
            "resources": [],
            "referrals": ["Svc_WellbeingAdvisor", "Svc_UCS"],
            "related": ["Concern_ExamAnxiety", "Concern_FailingModule", "Concern_Homesickness"],
        },
    ]

    # Sample student instance showing hasConcern property in the OWL schema
    g.add((NB.SampleStudent_UG001, RDF.type, NB.Student))
    g.add((NB.SampleStudent_UG001, RDFS.label, Literal("Illustrative Fictional Undergraduate (UG001)")))
    g.add((NB.SampleStudent_UG001, NB.hasConcern, NB.Concern_ExamAnxiety))
    g.add((NB.SampleStudent_UG001, NB.hasConcern, NB.Concern_DeadlineExtension))

    for c in concerns:
        cu = NB[c["id"]]
        g.add((cu, RDF.type, NB[c["type"]]))
        g.add((cu, NB.resourceTitle, Literal(c["title"])))
        g.add((cu, NB.applicableConcern, Literal(c["category"])))
        g.add((cu, NB.riskLevel, Literal(c["risk"])))
        g.add((cu, NB.triggerKeywords, Literal(c["keywords"])))
        g.add((cu, NB.queryExpansionTerms, Literal(c["expansion"])))
        g.add((cu, NB.urgencyNote, Literal(c["urgency"])))
        if c["clarify"]:
            g.add((cu, NB.clarifyingQuestion, Literal(c["clarify"])))
        for doc_id in c["docs"]:
            g.add((cu, NB.supportedBy, NB[doc_id]))
        for res_id in c["resources"]:
            g.add((cu, NB.recommendsResource, NB[res_id]))
        for ref_id in c["referrals"]:
            g.add((cu, NB.requiresReferral, NB[ref_id]))
        for h_id in c.get("helplines", []):
            g.add((cu, NB.escalatesTo, NB[h_id]))
        for rel_id in c.get("related", []):
            g.add((cu, NB.relatedTo, NB[rel_id]))

    return g


def main() -> None:
    ONTOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    g = build_ontology()
    g.serialize(destination=str(ONTOLOGY_TTL), format="turtle")
    g.serialize(destination=str(ONTOLOGY_OWL), format="xml")

    num_triples = len(g)
    num_classes = len(set(g.subjects(RDF.type, OWL.Class)))
    num_obj_props = len(set(g.subjects(RDF.type, OWL.ObjectProperty)))
    num_data_props = len(set(g.subjects(RDF.type, OWL.DatatypeProperty)))
    print(f"Ontology built successfully!")
    print(f"  Turtle: {ONTOLOGY_TTL}")
    print(f"  OWL/XML: {ONTOLOGY_OWL}")
    print(f"  Triples: {num_triples} | Classes: {num_classes} | ObjectProperties: {num_obj_props} | DatatypeProperties: {num_data_props}")


if __name__ == "__main__":
    main()
