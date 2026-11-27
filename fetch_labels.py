"""Download official FDA drug labels (prescribing information) from the free openFDA API.
Run once:  python fetch_labels.py   -> writes labels.json"""
import json, time, urllib.parse, urllib.request

# brand name used in the openFDA search, display name
DRUGS = ["Keytruda", "Ozempic", "Humira", "Eliquis", "Jardiance", "Lipitor", "Glucophage",
         "Xarelto", "Entresto", "Januvia", "Zoloft", "Synthroid", "Lantus", "Opdivo", "Herceptin"]

SECTIONS = ["boxed_warning", "indications_and_usage", "dosage_and_administration", "dosage_forms_and_strengths",
            "contraindications", "warnings_and_cautions", "adverse_reactions", "drug_interactions",
            "use_in_specific_populations", "pregnancy", "lactation", "pediatric_use", "geriatric_use",
            "renal_impairment", "hepatic_impairment", "overdosage", "description", "clinical_pharmacology",
            "mechanism_of_action", "pharmacokinetics", "clinical_studies", "how_supplied", "storage_and_handling"]

def fetch(brand):
    q = f'openfda.brand_name:"{brand}" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
    url = "https://api.fda.gov/drug/label.json?" + urllib.parse.urlencode({"search": q, "limit": 5})
    with urllib.request.urlopen(url, timeout=60) as r:
        results = json.load(r)["results"]
    # keep the label with the most text (the full prescribing information)
    return max(results, key=lambda x: sum(len(" ".join(x.get(s, []))) for s in SECTIONS))

labels = []
for brand in DRUGS:
    try:
        lab = fetch(brand)
    except Exception as e:
        print("skip", brand, e); continue
    of = lab.get("openfda", {})
    sections = {s: " ".join(lab[s]) for s in SECTIONS if lab.get(s)}
    labels.append({
        "drug": brand,
        "generic_name": ", ".join(of.get("generic_name", [])).title(),
        "manufacturer": ", ".join(of.get("manufacturer_name", [])),
        "set_id": lab.get("set_id"),
        "effective_time": lab.get("effective_time"),
        "url": f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={lab.get('set_id')}",
        "sections": sections,
    })
    print(f"{brand:12s} {len(sections):2d} sections {sum(map(len, sections.values())):>8,} chars")
    time.sleep(0.5)

json.dump(labels, open("labels.json", "w"), indent=1)
print("saved", len(labels), "labels")
