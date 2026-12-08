# Generates a synthetic dataset of OSINT-style incident reports.
# No real or classified data is used.

import random
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)

# fixed start date so the dataset is the same on every run
START_DATE = datetime(2026, 3, 16)

CATEGORIES = [
    "Border Activity",
    "Cyber Incident",
    "Civil Unrest",
    "Natural Disaster Response",
    "Maritime Activity",
    "Airspace Violation",
    "Supply Chain Disruption",
    "Diplomatic Development",
]

LOCATIONS = [
    ("Delhi", 28.6139, 77.2090),
    ("Jammu", 32.7266, 74.8570),
    ("Srinagar", 34.0837, 74.7973),
    ("Leh", 34.1526, 77.5770),
    ("Amritsar", 31.6340, 74.8723),
    ("Mumbai", 19.0760, 72.8777),
    ("Guwahati", 26.1445, 91.7362),
    ("Chennai", 13.0827, 80.2707),
]

TEMPLATES = {
    "Border Activity": [
        "Patrol units observed increased activity.",
        "Suspicious movement detected near border post.",
        "Unidentified vehicles spotted near the border checkpoint.",
        "Increased troop movement reported along the frontier.",
    ],
    "Cyber Incident": [
        "Unusual login activity reported on critical system.",
        "Phishing emails targeted government staff accounts.",
        "Malware detected on a government network server.",
        "Suspicious network traffic flagged by security team.",
    ],
    "Civil Unrest": [
        "Public disturbance reported by local authorities.",
        "Large protest gathering reported in city centre.",
        "Police dispersed crowd after minor clashes.",
        "Strike called by local groups affected daily life.",
    ],
    "Natural Disaster Response": [
        "Emergency response teams deployed after heavy rainfall.",
        "Relief operations started in flood affected areas.",
        "Rescue teams sent after landslide blocked highway.",
        "Earthquake tremors felt and relief camps set up.",
    ],
    "Maritime Activity": [
        "Coastal surveillance detected suspicious vessel activity.",
        "Unidentified ship spotted near territorial waters.",
        "Coast guard intercepted fishing boat near maritime boundary.",
        "Increased naval traffic observed in shipping lane.",
    ],
    "Airspace Violation": [
        "Unidentified aircraft detected near restricted airspace.",
        "Drone sighting reported close to military airbase.",
        "Radar picked up unknown flying object at night.",
        "Helicopter entered no-fly zone without clearance.",
    ],
    "Supply Chain Disruption": [
        "Logistics network affected by transportation delays.",
        "Major supply route disruption reported.",
        "Fuel shortage reported at regional depot.",
        "Shipment of medical supplies delayed at warehouse.",
    ],
    "Diplomatic Development": [
        "Diplomatic statement issued following regional developments.",
        "Bilateral talks held between foreign ministers.",
        "Trade delegation visit concluded with joint statement.",
        "New cooperation agreement signed with neighbouring country.",
    ],
}

SEVERITY_WEIGHTS = {"Low": 0.55, "Medium": 0.30, "High": 0.12, "Critical": 0.03}


def generate_dataset(n=1200, num_days=180):
    rows = []
    start_date = START_DATE

    for i in range(n):
        category = random.choice(CATEGORIES)
        loc_name, lat, lon = random.choice(LOCATIONS)
        text = random.choice(TEMPLATES[category])
        severity = random.choices(
            list(SEVERITY_WEIGHTS.keys()), weights=list(SEVERITY_WEIGHTS.values())
        )[0]

        # spike windows: these days get higher severity for the anomaly demo
        day_offset = random.randint(0, num_days)
        if day_offset in (30, 31, 90, 91, 92):
            severity = random.choices(["Medium", "High", "Critical"], weights=[0.4, 0.4, 0.2])[0]

        timestamp = start_date + timedelta(
            days=day_offset, hours=random.randint(0, 23), minutes=random.randint(0, 59)
        )

        rows.append(
            {
                "id": i + 1,
                "timestamp": timestamp,
                "location": loc_name,
                "lat": lat,
                "lon": lon,
                "category": category,
                "severity": severity,
                "report_text": text,
            }
        )

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("threat_reports.csv", index=False)
    print(f"Generated {len(df)} synthetic records -> threat_reports.csv")
    print(df.head())
