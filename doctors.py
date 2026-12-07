from __future__ import annotations

DOCTORS: list[dict] = [
    {"name": "Dr. Priya Sharma", "specialty": "Dermatology", "city": "Mumbai", "rating": 4.9, "phone": "+91-98201-11111", "clinic": "SkinCare Clinic, Bandra"},
    {"name": "Dr. Arjun Mehta", "specialty": "Dermatology & Cosmetology", "city": "Mumbai", "rating": 4.7, "phone": "+91-98201-22222", "clinic": "Mehta Skin Centre, Andheri"},
    {"name": "Dr. Kavitha Rao", "specialty": "Dermatology", "city": "Bangalore", "rating": 4.8, "phone": "+91-98301-33333", "clinic": "DermaCare, Koramangala"},
    {"name": "Dr. Suresh Nair", "specialty": "Dermatology & Venereology", "city": "Bangalore", "rating": 4.6, "phone": "+91-98301-44444", "clinic": "Nair Skin Institute, Indiranagar"},
    {"name": "Dr. Meena Joshi", "specialty": "Cosmetic Dermatology", "city": "Delhi", "rating": 4.8, "phone": "+91-98101-55555", "clinic": "Glow Derma, Connaught Place"},
    {"name": "Dr. Ramesh Gupta", "specialty": "Dermatology", "city": "Delhi", "rating": 4.5, "phone": "+91-98101-66666", "clinic": "Gupta Skin Clinic, Lajpat Nagar"},
    {"name": "Dr. Anita Desai", "specialty": "Dermatology", "city": "Chennai", "rating": 4.7, "phone": "+91-98401-77777", "clinic": "Chennai Skin Centre, T. Nagar"},
    {"name": "Dr. Vijay Kumar", "specialty": "Dermatology & Oncology", "city": "Chennai", "rating": 4.9, "phone": "+91-98401-88888", "clinic": "MedDerm, Anna Nagar"},
    {"name": "Dr. Pooja Verma", "specialty": "Dermatology", "city": "Hyderabad", "rating": 4.6, "phone": "+91-98501-99999", "clinic": "Verma Skin Solutions, Banjara Hills"},
    {"name": "Dr. Anil Patel", "specialty": "Dermatology & Allergy", "city": "Hyderabad", "rating": 4.7, "phone": "+91-98501-10101", "clinic": "Patel DermaAllergy, Jubilee Hills"},
    {"name": "Dr. Sneha Pillai", "specialty": "Dermatology", "city": "Pune", "rating": 4.8, "phone": "+91-98201-20202", "clinic": "Pillai Skin Clinic, Koregaon Park"},
    {"name": "Dr. Rohit Shah", "specialty": "Cosmetic Dermatology", "city": "Pune", "rating": 4.5, "phone": "+91-98201-30303", "clinic": "Shah Aesthetics, Viman Nagar"},
]

# Specialty keywords mapped loosely to conditions
_SPECIALTY_MAP: dict[str, list[str]] = {
    "acne":              ["cosmetology", "cosmetic", "dermatology"],
    "eczema":            ["allergy", "dermatology"],
    "psoriasis":         ["dermatology"],
    "fungal infection":  ["dermatology", "venereology"],
    "rosacea":           ["dermatology", "cosmetology", "cosmetic"],
    "suspicious lesion": ["oncology", "dermatology"],
}


def suggest_doctors(condition: str, city: str | None = None) -> list[dict]:
    """Return up to 3 ranked doctors matching condition and optional city."""
    condition_key = condition.lower()
    preferred_keywords = _SPECIALTY_MAP.get(condition_key, ["dermatology"])

    def _score(doc: dict) -> tuple[int, float]:
        city_match = 0
        if city and city.strip().lower() == doc["city"].lower():
            city_match = 1
        spec_lower = doc["specialty"].lower()
        # Score by how early a preferred keyword matches
        for idx, kw in enumerate(preferred_keywords):
            if kw in spec_lower:
                return (city_match, doc["rating"] + (len(preferred_keywords) - idx) * 0.1)
        return (city_match, doc["rating"])

    ranked = sorted(DOCTORS, key=_score, reverse=True)
    return ranked[:3]
