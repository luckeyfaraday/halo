"""Coherent Spanish geography: postcode -> municipality -> province -> landline prefix.

Uses ``datagen/data/es_postcodes.tsv`` (GeoNames, CC BY 4.0) via direct file path
so it runs inside the Halo container with zero package installation.
"""
from __future__ import annotations

import random
import unicodedata
from bisect import bisect
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

PROVINCES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "01": (("Álava", "Araba", "Araba/Álava"), ("945",)),
    "02": (("Albacete",), ("967",)),
    "03": (("Alicante", "Alacant"), ("965", "966")),
    "04": (("Almería",), ("950",)),
    "05": (("Ávila",), ("920",)),
    "06": (("Badajoz",), ("924",)),
    "07": (("Illes Balears", "Baleares", "Islas Baleares"), ("971",)),
    "08": (("Barcelona",), ("93",)),
    "09": (("Burgos",), ("947",)),
    "10": (("Cáceres",), ("927",)),
    "11": (("Cádiz",), ("956",)),
    "12": (("Castellón", "Castelló"), ("964",)),
    "13": (("Ciudad Real",), ("926",)),
    "14": (("Córdoba",), ("957",)),
    "15": (("A Coruña", "La Coruña"), ("981",)),
    "16": (("Cuenca",), ("969",)),
    "17": (("Girona", "Gerona"), ("972",)),
    "18": (("Granada",), ("958",)),
    "19": (("Guadalajara",), ("949",)),
    "20": (("Gipuzkoa", "Guipúzcoa"), ("943",)),
    "21": (("Huelva",), ("959",)),
    "22": (("Huesca",), ("974",)),
    "23": (("Jaén",), ("953",)),
    "24": (("León",), ("987",)),
    "25": (("Lleida", "Lérida"), ("973",)),
    "26": (("La Rioja",), ("941",)),
    "27": (("Lugo",), ("982",)),
    "28": (("Madrid",), ("91",)),
    "29": (("Málaga",), ("952", "951")),
    "30": (("Murcia",), ("968",)),
    "31": (("Navarra",), ("948",)),
    "32": (("Ourense", "Orense"), ("988",)),
    "33": (("Asturias",), ("985", "984")),
    "34": (("Palencia",), ("979",)),
    "35": (("Las Palmas",), ("928",)),
    "36": (("Pontevedra",), ("986",)),
    "37": (("Salamanca",), ("923",)),
    "38": (("Santa Cruz de Tenerife",), ("922",)),
    "39": (("Cantabria",), ("942",)),
    "40": (("Segovia",), ("921",)),
    "41": (("Sevilla",), ("954", "955")),
    "42": (("Soria",), ("975",)),
    "43": (("Tarragona",), ("977",)),
    "44": (("Teruel",), ("978",)),
    "45": (("Toledo",), ("925",)),
    "46": (("Valencia", "València"), ("96",)),
    "47": (("Valladolid",), ("983",)),
    "48": (("Bizkaia", "Vizcaya"), ("94",)),
    "49": (("Zamora",), ("980",)),
    "50": (("Zaragoza",), ("976",)),
    "51": (("Ceuta",), ("956",)),
    "52": (("Melilla",), ("952",)),
}

BIG_CITIES: dict[str, int] = {
    "Madrid": 3300, "Barcelona": 1650, "Valencia": 800, "Sevilla": 685, "Zaragoza": 680,
    "Málaga": 580, "Murcia": 460, "Palma de Mallorca": 420, "Las Palmas de Gran Canaria": 380,
    "Bilbao": 345, "Alicante": 340, "Córdoba": 320, "Valladolid": 300, "Vigo": 295, "Gijón": 270,
    "L'Hospitalet de Llobregat": 265, "Vitoria-Gasteiz": 255, "A Coruña": 245, "Elche": 235,
    "Granada": 230, "Terrassa": 225, "Oviedo": 220, "Badalona": 220, "Cartagena": 215,
    "Sabadell": 215, "Jerez de la Frontera": 212, "Móstoles": 210, "Santa Cruz de Tenerife": 210,
    "Pamplona": 200, "Almería": 200, "Alcalá de Henares": 195, "Fuenlabrada": 190, "Leganés": 188,
    "Donostia / San Sebastián": 188, "Getafe": 185, "Burgos": 175, "Albacete": 173,
    "Santander": 172, "Castellón de la Plana/Castelló de la Plana": 172, "Alcorcón": 170,
    "Logroño": 151, "Badajoz": 150, "Marbella": 147, "Salamanca": 144, "Huelva": 143,
    "Lleida": 140, "Tarragona": 135, "Dos Hermanas": 135, "Torrejón de Ardoz": 132, "Parla": 130,
    "Mataró": 128, "León": 122, "Algeciras": 122, "Cádiz": 114, "Jaén": 112, "Ourense": 104,
    "Girona": 103, "Santiago de Compostela": 98, "Lugo": 98, "Cáceres": 96, "Guadalajara": 87,
    "Melilla": 86, "Toledo": 85, "Ceuta": 83, "Pontevedra": 83, "Palencia": 78, "Ciudad Real": 75,
    "Zamora": 61, "Ávila": 58, "Cuenca": 54, "Huesca": 53, "Segovia": 51, "Soria": 40, "Teruel": 36,
    "Benidorm": 70, "Torrevieja": 85, "Reus": 105, "Getxo": 78, "Sant Cugat del Vallès": 92,
    "Pozuelo de Alarcón": 87, "Las Rozas de Madrid": 96, "Majadahonda": 72, "Rivas-Vaciamadrid": 95,
    "Gandia": 75, "Ponferrada": 63, "Talavera de la Reina": 83, "Ferrol": 64, "Manresa": 78,
}

_DATA_FILE = Path(__file__).resolve().parent / "data" / "es_postcodes.tsv"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c))


@dataclass(frozen=True)
class Place:
    postcode: str
    city: str
    province: str
    province_code: str

    @property
    def phone_prefixes(self) -> tuple[str, ...]:
        return PROVINCES[self.province_code][1]

    @property
    def same_name(self) -> bool:
        return _norm(self.city) == _norm(self.province) or _norm(self.province) in _norm(self.city)


@lru_cache(maxsize=1)
def _table() -> tuple[list[tuple[str, str]], list[int], list[float]]:
    text = _DATA_FILE.read_text(encoding="utf-8")
    rows = [tuple(line.split("\t", 1)) for line in text.splitlines() if "\t" in line]
    rows = [(pc, city[:1].upper() + city[1:]) for pc, city in rows if pc[:2] in PROVINCES]
    big = {_norm(k): v for k, v in BIG_CITIES.items()}
    counts: dict[str, int] = {}
    for _, city in rows:
        k = _norm(city)
        if k in big:
            counts[k] = counts.get(k, 0) + 1
    big_idx: list[int] = []
    weights: list[float] = []
    for i, (_, city) in enumerate(rows):
        k = _norm(city)
        if k in big:
            big_idx.append(i)
            weights.append(big[k] / counts[k])
    return rows, big_idx, list(accumulate(weights))


def _city_form(rng: random.Random, name: str) -> str:
    if "/" not in name:
        return name
    parts = [p.strip() for p in name.split("/") if p.strip()]
    r = rng.random()
    if r < 0.15:
        return "-".join(parts)
    return parts[1] if r < 0.6 and len(parts) > 1 else parts[0]


def sample_place(rng: random.Random, big_city_share: float = 0.55) -> Place:
    rows, big_idx, cum = _table()
    if big_idx and rng.random() < big_city_share:
        i = big_idx[bisect(cum, rng.random() * cum[-1])]
    else:
        i = rng.randrange(len(rows))
    pc, city = rows[i]
    names = PROVINCES[pc[:2]][0]
    province = names[0] if len(names) == 1 or rng.random() < 0.7 else rng.choice(names[1:])
    return Place(pc, _city_form(rng, city), province, pc[:2])
