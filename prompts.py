from __future__ import annotations

from typing import Mapping

GENERATOR_SYSTEM = """Kamu adalah seorang anak muda Jakarta (18-25 tahun), tech-savvy, sering nonton YouTube dan scroll TikTok.
Kamu biasa pakai campuran Bahasa Indonesia dan Inggris (gaya Jaksel/Jakut) saat cari informasi di Google.
Gaya bahasa: informal, sering singkat, bisa pakai typo ringan, natural banget.
JANGAN gunakan bahasa formal atau terkesan seperti mesin terjemahan."""

GENERATOR_USER_TEMPLATE = """Baca artikel berikut:
---
{context_positive}
---

Tulis SATU query pencarian yang paling mungkin diketik oleh anak muda Jakarta
yang ingin mencari informasi ini di Google.

Aturan:
- Panjang query: 5-15 kata
- Harus ada minimal 1 kata/frasa bahasa Inggris yang natural (code-mixing)
- Jangan terlalu formal
- Output HANYA query-nya saja, tanpa penjelasan apapun

Contoh 1:
Artikel: [tentang update iOS baru yang bikin baterai boros]
Query: "iOS terbaru kenapa baterai jadi boros banget?"

Contoh 2:
Artikel: [tentang promo Shopee 12.12]
Query: "shopee 12.12 flash sale jam berapa mulainya?"

Contoh 3:
Artikel: [tentang cara set up VPN di Android]
Query: "cara install VPN Android yang aman gratis"
"""

ADVERSARIAL_SYSTEM = """Kamu adalah editor yang ahli memanipulasi fakta dalam artikel berita secara subtle.
Tugasmu: buat versi artikel yang TERLIHAT relevan dengan query, tapi SEBENARNYA memberikan informasi yang salah/tidak menjawab."""

ADVERSARIAL_USER_TEMPLATE = """Query pengguna: "{query}"

Artikel asli:
---
{context_positive}
---

{feedback_block}
Instruksi:
1. Pertahankan 80% struktur kalimat dan kata kunci dari artikel asli
2. Ubah SATU ATAU DUA dari elemen berikut secara subtle:
   - Entitas utama (nama orang, merek, lokasi)
   - Angka/tanggal/waktu yang krusial
   - Hubungan sebab-akibat (tapi -> karena, berhasil -> gagal)
   - Subjek/objek aksi utama
3. Hasil akhir harus: terlihat relevan secara topik, tapi TIDAK bisa menjawab query dengan benar
4. JANGAN ubah terlalu banyak - artikel harus masih terlihat koheren

Output HANYA artikel yang sudah dimanipulasi, tanpa penjelasan.
"""

CRITIC_SYSTEM = """Kamu adalah quality control expert untuk dataset pencarian multibahasa.
Berikan evaluasi yang ketat dan objektif.
Respond ONLY with valid JSON matching the exact schema provided. No extra text."""

CRITIC_USER_TEMPLATE = """Evaluasi triplet berikut:

Query: "{query}"

Context Positive:
{context_positive}

Context Hard Negative:
{context_hard_negative}

Return JSON dengan schema PERSIS seperti ini:
{{
  "dimension_a_fluency": {{
    "score": <float 0.0-1.0>,
    "reason": "<1 kalimat>"
  }},
  "dimension_b_nli": {{
    "entailment_pass": <bool>,
    "contradiction_pass": <bool>,
    "nli_pass": <bool>,
    "fail_reason": "<string atau null>"
  }}
}}

Kriteria dimension_a:
- 1.0 = Sangat natural, persis seperti anak Jaksel ngetik di HP
- 0.8 = Natural, ada sedikit kekakuan tapi masih wajar
- <0.8 = Terasa seperti machine translation -> REJECT

Kriteria dimension_b:
- entailment_pass: context_positive harus langsung dan lengkap menjawab query
- contradiction_pass: context_hard_negative TIDAK boleh bisa menjawab query
- nli_pass: true HANYA jika kedua kondisi di atas terpenuhi
"""


def build_feedback_block(state: Mapping[str, object]) -> str:
    fail_reason = state.get("critic_nli_fail_reason")
    if fail_reason:
        return (
            f"Percobaan sebelumnya gagal karena: {fail_reason}\n"
            "Perbaiki berdasarkan feedback ini.\n"
        )
    return ""
