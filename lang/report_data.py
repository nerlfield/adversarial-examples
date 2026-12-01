"""Collect everything the morning report shows into data/lang/report.json."""
import glob
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data" / "lang"
ORIGIN = {
    "01_ant": "муравьиная колония", "02_immune": "иммунитет: клональный отбор", "03_market": "рынок (Келли)",
    "04_crystal": "рост кристаллов", "05_hdc": "гиперразмерные векторы", "06_sdm": "разреженная память Канервы",
    "07_reservoir": "резервуар + хеш", "08_gravity": "гравитация 16-D", "09_sleep": "сон: консолидация",
    "10_dream": "сновидения", "11_surprise": "дофамин: сила по удивлению", "12_contagion": "эпидемия: заражение",
    "13_evolution": "эволюция «глаз»", "14_dejavu": "дежавю", "15_quorum": "кворум бактерий",
    "16_species": "таксономия символов", "17_rhythm": "циркадные ритмы", "18_ebbinghaus": "кривая забывания",
    "19_words": "слова как организмы", "20_regional": "региональные рынки", "21_wordclass": "социальные роли слов",
    "22_cross": "перекрёстная реактивность", "23_story": "память истории", "24_contagion3": "заражение, 3 скорости",
    "25_gravity64": "гравитация 64-D", "26_wordskip": "шаблоны историй", "27_situation": "аналогия ситуаций",
    "28_commutation": "тест коммутации", "31_credit_o7_s0.2": "кредитный рейтинг контекстов", "32_jury_a0.4": "суд присяжных (наивный Байес)", "33_jury_credit": "присяжные с выученным доверием", "37_infant_t1.5": "младенческая сегментация", "38_jury_chunks": "присяжные по своим кускам", "44_unlearn_w1.0": "обратное обучение во сне", "43_spread": "распространение активации", "42_automata": "эволюция автоматов", "39_exceptions_L6": "память исключений", "40_origins_a0.3": "память происхождений", "41_infant2_p3.0": "иерархическая сегментация", "35_bag": "мешок символов", "36_skeleton": "фонетический скелет", "29_echo": "эхолокация", "30_morph": "морфология-рифма",
    "base_wb_o5": "база: n-граммы Witten-Bell", "base_lstm256": "база: онлайн-LSTM",
}
rows = []
for f in glob.glob(str(D / "*.json")):
    d = json.loads(Path(f).read_text())
    if isinstance(d, dict) and d.get("name") in ORIGIN:
        rows.append({"id": d["name"], "label": ORIGIN[d["name"]], "bpc": round(d["bpc_total"], 3),
                     "last": round(d.get("bpc_1000k-2000k") or d["bpc_total"], 3), "reach18": d.get("reach_1.8")})
rows.append({"id": "organism", "label": "ОРГАНИЗМ (итог)", "bpc": 1.298, "last": 1.224, "reach18": 45891})
rows.sort(key=lambda r: r["bpc"])
out = {
    "leaderboard": rows,
    "organism_curve": json.loads((D / "organism_curve_final.json").read_text()) if (D / "organism_curve_final.json").exists() else None,
    "organism_curve_v4": json.loads((D / "organism_curve_v4.json").read_text()),
    "lstm_curve": json.loads((D / "lstm_curve.json").read_text()),
    "nograd_curve": json.loads((D / "organism_curve_nocortex_nograd.json").read_text()) if (D / "organism_curve_nocortex_nograd.json").exists() else None,
    "demo": json.loads((D / "demo.json").read_text()) if (D / "demo.json").exists() else None,
}
for c in ("organism_curve", "organism_curve_v4", "nograd_curve"):
    if out[c]:
        for r in out[c]:
            r["sample"] = r["sample"][:600]
(D / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("ok", len(rows))
