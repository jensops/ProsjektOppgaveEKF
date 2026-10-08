# -*- coding: utf-8 -*-
"""Lager Word-dokumentet som dokumenterer filteret fra løst koblet EKF til dagens løsning."""
import json
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NavEKF15_SDC2023_dokumentasjon_v2.docx")
TWO = json.load(open(sys.argv[1], encoding="utf-8")) if len(sys.argv) > 1 else None

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
for s in ("Heading 1", "Heading 2", "Heading 3"):
    doc.styles[s].font.name = "Calibri"
    doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.2)


def h(text, level=1):
    doc.add_heading(text, level)


def p(text, bold=False, italic=False):
    par = doc.add_paragraph()
    r = par.add_run(text)
    r.bold, r.italic = bold, italic
    par.paragraph_format.space_after = Pt(6)
    return par


def bullets(items):
    for it in items:
        par = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            par.add_run(it[0]).bold = True
            par.add_run(" " + it[1])
        else:
            par.add_run(it)
        par.paragraph_format.space_after = Pt(2)


def code(text):
    par = doc.add_paragraph()
    r = par.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(9.5)
    par.paragraph_format.left_indent = Cm(0.6)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def table(header, rows, widths=None, mono_first=False, size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, x in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(x)
        r.bold = True
        r.font.size = Pt(size)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, x in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(x))
            r.font.size = Pt(size)
            if mono_first and i == 0:
                r.font.name = "Consolas"
                r.font.size = Pt(size - 0.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ---------------------------------------------------------------------------------------------
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = t.add_run("GNSS/INS-posisjonering med smarttelefon")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
t = doc.add_paragraph()
r = t.add_run("Dokumentasjon av NavEKF15 på Google Smartphone Decimeter Challenge 2023: fra løst koblet filter med WLS til tett koblet filter med bærebølgefase, klokketilstander, basestasjon og to runder")
r.font.size = Pt(13)
p("Status per 7. oktober 2026. Jens (NTNU). Koden ligger i repoet ProsjektOppgaveEKF (github.com/jensops/ProsjektOppgaveEKF).", italic=True)

# ---------------------------------------------------------------------------------------------
h("1. Sammendrag")
p("Arbeidet handler om ett Kalman-filter, NavEKF15, og hvordan det er bygget ut steg for steg. Kapittel 3 beskriver filteret "
  "selv: tilstandsvektor, tidsoppdatering og måleoppdatering, med ligningene slik de står i koden. Kapittel 4–10 beskriver "
  "hvert steg som en endring i filteret: hvilke tilstander som kom til, hva målevektoren og målematrisen H inneholder, og "
  "hvordan målestøyen R og prosesstøyen Q settes. Målet er GSDC-score: snittet av 50- og 95-persentilen av horisontal feil "
  "mot fasit, i meter.")
p("Resultat på Kaggle (testsettet, 40 turer, sen innsending):", bold=True)
table(["Steg", "Fil", "Privat", "Offentlig"], [
    ["Telefonens WLS, ubehandlet (baseline)", "submission_wls.csv", "4,862", "4,013"],
    ["Tett koblet filter med fase", "submission.csv", "3,600", "2,889"],
    ["+ klokketilstander", "submission_klokke.csv", "3,132", "2,605"],
    ["+ basestasjon", "submission_base.csv", "2,406", "1,841"],
    ["+ rettet fortegn på fasen (Samsung A)", "submission_base2.csv", "2,372", "1,841"],
    ["+ to runder med siling", "submission_base3.csv", "1,797", "1,748"],
], widths=[7.2, 4.6, 2.0, 2.2])
p("Feilen er redusert med 63 % mot WLS på den private delen. Vinnerne av konkurransen ligger på 0,88–0,93 m privat "
  "(Motooka 0,883, Suzuki 0,928).")
p("Resultat på treningssettet (156 turer med fasit, hele turen):", bold=True)
rows = [
    ["Telefonens WLS", "4,51", "2,43", "6,59", "4,68", "3,84"],
    ["Løst koblet EKF (WLS-posisjon + Doppler-hastighet)", "3,59", "2,08", "5,10", "3,72", "3,03"],
    ["Tett koblet EKF med bærebølgefase", "2,75", "1,68", "3,82", "2,49", "2,33"],
    ["+ klokketilstander", "2,37", "1,44", "3,29", "2,12", "1,89"],
    ["+ basestasjon (153 turer)", "1,57", "0,89", "2,24", "1,51", "1,32"],
]
if TWO:
    rows.append(["+ to runder med siling", TWO["score"], TWO["p50"], TWO["p95"], TWO["mean"], TWO["median"]])
table(["Løsning", "Score, alle epoker", "P50", "P95", "Snitt per tur", "Median per tur"], rows, widths=[6.6, 2.3, 1.5, 1.5, 2.1, 2.1])
p("«Score, alle epoker» er regnet slik Motooka (2026) gjør: alle epoker fra alle turer samles før persentilene tas. "
  "«Snitt per tur» er Kaggles måte. Tallene for basestasjon gjelder de 153 turene der basedata finnes; uten basestasjon er "
  "de samme turene 2,38 m.")

# ---------------------------------------------------------------------------------------------
h("2. Data og evaluering")
h("2.1 Datasettet", 2)
bullets([
    ("Kilde:", "Kaggle «Google Smartphone Decimeter Challenge 2023» (mappen smartphone-decimeter-2023/sdc2023/)."),
    ("Treningssett:", "65 kjøreturer, 156 kombinasjoner av tur og telefon, med fasit fra et NovAtel SPAN-system (ground_truth.csv)."),
    ("Testsett:", "40 kombinasjoner av tur og telefon, uten fasit. Scores bare ved innsending til Kaggle."),
    ("Per telefon og tur:", "device_gnss.csv (én rad per satellitt og sekund, med Googles ferdige satellittposisjoner, "
     "klokke- og atmosfærekorreksjoner og telefonens WLS-posisjon), device_imu.csv (akselerometer og gyro, ca. 100–400 Hz) "
     "og supplemental/gnss_log.txt (rålogg)."),
    ("Telefoner:", "Pixel 4/4 XL/5/5a/6 Pro/7/7 Pro, Xiaomi Mi 8, Samsung S20 Ultra (sm-g988b), S21 Ultra, S22 Ultra (sm-s908b), "
     "S8+ (sm-g955f) og Samsung A-serien (a205u, a217m, a226b, a325f, a505g, a505u, a600t m.fl.)."),
])
h("2.2 Hvordan scoren regnes", 2)
p("For hver epoke regnes horisontal avstand mellom estimert posisjon og fasit. Score = (P50 + P95) / 2. "
  "Tre måter å slå sammen turene på er brukt, og de gir ulike tall for samme løsning:")
bullets([
    ("Samlet over alle epoker", "(Motooka 2026): alle epoker fra alle turer i én mengde. Lange turer teller mest."),
    ("Snitt per tur", "(Kaggle): score regnes per tur, så snittet. Én dårlig tur trekker mye."),
    ("Median per tur:", "robust mot enkeltturer; brukt mest under utviklingen."),
])
p("I sdc2023.evaluate() droppes de første 10 sekundene etter at filteret starter (T_SKIP_S = 10). Filteret starter først når "
  "bilen kjører (se 4.2). Kaggle scorer derimot hele turen, også mens bilen står stille før start; der brukes reserveløsningen i kapittel 11.")
h("2.3 Kontroll mot overtilpasning", 2)
p("Parametrene i det tett koblede filteret ble valgt på 71 turer (sdc2023_ekf/turer_brukt_til_tuning.txt). De øvrige 85 turene "
  "ble aldri brukt til valg av parametre. Tett koblet filter med fase ga 2,70 m på de 71 og 2,79 m på de 85, så løsningen er ikke "
  "overtilpasset. Klokketilstander, basestasjon og to runder er verifisert på alle 156 og på Kaggle.")


def eq(text):
    par = doc.add_paragraph()
    r = par.add_run(text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(11)
    par.paragraph_format.left_indent = Cm(1.0)
    par.paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------------------------------------
h("3. Kalman-filteret NavEKF15")
p("Kjernen i arbeidet er et utvidet Kalman-filter (EKF) på feiltilstandsform med 15 tilstander, insgnss_tools/NavEKF15.py. "
  "Filteret holder en full navigasjonsløsning (posisjon, hastighet, orientering, sensorbias) som integreres fra IMU-en, og "
  "estimerer feilen i denne løsningen. Etter hver måleoppdatering legges den estimerte feilen inn i navigasjonsløsningen, og "
  "feiltilstanden nullstilles. Alle stegene i kapittel 4–10 er endringer i dette filteret eller i målingene det får.")
h("3.1 Tilstandsvektor", 2)
table(["Indeks", "Feiltilstand", "Enhet", "Navigasjonsstørrelse som korrigeres"], [
    ["0–2", "δr: posisjonsfeil nord, øst, ned", "m", "Posisjon (breddegrad, lengdegrad, høyde)"],
    ["3–5", "δv: hastighetsfeil nord, øst, ned", "m/s", "Hastighet i NED"],
    ["6–8", "δq: orienteringsfeil (vektordelen av en liten kvaternion, altså halve vinkelfeilen)", "–", "Kvaternion fra NED til bilens ramme"],
    ["9–11", "δb_a: akselerometerbias", "m/s²", "Akselerometerbias"],
    ["12–14", "δb_g: gyrobias", "rad/s", "Gyrobias"],
], widths=[1.6, 6.6, 1.4, 6.4])
p("Fra kapittel 6 utvides vektoren med én ambiguitet per satellitt og signal, og fra kapittel 7 med én forskyvning per "
  "signaltype. Typisk størrelse er da 15 + 5–7 + 15–25 tilstander, og antallet endrer seg fra sekund til sekund.")
h("3.2 Tidsoppdatering (prediksjon)", 2)
p("Kjøres for hvert IMU-sample (100–400 Hz). Først fjernes estimert bias fra målingene, så integreres navigasjonsløsningen:")
eq("a = a_målt − b_a,   ω = ω_målt − b_g")
eq("q ← q ⊗ [1, ½·ω·Δt]")
eq("v ← v + Δt · (C_b→n · a + g),   g = [0, 0, 9,80665]")
eq("r ← r + Δt · ṙ(v, r)        (bredde, lengde, høyde fra hastighet i NED)")
p("Feildynamikken er lineær, δẋ = F·δx + G·w, med disse blokkene (resten er null):")
table(["Blokk i F", "Verdi", "Betydning"], [
    ["F[δr, δv]", "I", "Posisjonsfeil vokser med hastighetsfeil"],
    ["F[δv_ned, δr_ned]", "−2g / R", "Høydekanalens tyngdegradient"],
    ["F[δv, δq]", "−2 · C_b→n · [a×]", "Orienteringsfeil roterer den målte akselerasjonen"],
    ["F[δv, δb_a]", "−C_b→n", "Akselerometerbias"],
    ["F[δq, δq]", "−[ω×]", "Orienteringsfeilens egen dynamikk"],
    ["F[δq, δb_g]", "−½ · I", "Gyrobias"],
    ["F[δb_a, δb_a]", "−1/τ_a · I", "Første ordens Markov, τ_a = 100 s"],
    ["F[δb_g, δb_g]", "−1/τ_g · I", "Første ordens Markov, τ_g = 50 s"],
], widths=[3.6, 4.0, 8.4])
p("Prosesstøyen har 12 komponenter (akselerometerstøy, gyrostøy og drivstøy for de to biasprosessene):")
eq("R_w = diag(σ_a² · I,  σ_g² · I,  2σ_ba²/τ_a · I,  2σ_bg²/τ_g · I)")
eq("G[δv, a-støy] = −C_b→n,   G[δq, g-støy] = −½·I,   G[δb_a] = I,   G[δb_g] = I")
p("Diskretisering og kovarians:")
eq("Φ = I + F·Δt")
eq("Q = (Φ·Δt) · G · R_w · Gᵀ        (symmetrisert)")
eq("P ← Φ · P · Φᵀ + Q")
h("3.3 Måleoppdatering (korreksjon)", 2)
p("Kjøres én gang per sekund, når GNSS-målingene kommer. Med innovasjon y (målt minus forventet), målematrise H og målestøy R:")
eq("S = H · P · Hᵀ + R")
eq("K = P · Hᵀ · S⁻¹")
eq("δx = K · y")
eq("P ← (I − K·H) · P · (I − K·H)ᵀ + K · R · Kᵀ        (Joseph-form)")
p("Joseph-formen brukes fordi den holder P symmetrisk og positivt definit også når R endres underveis (kapittel 5.4). "
  "Korreksjonen legges så inn i navigasjonsløsningen (ApplyCorrection):")
eq("høyde ← høyde − δr_ned,   bredde ← bredde + δr_nord / (R + h),   lengde ← lengde + δr_øst / ((R + h)·cos φ)")
eq("v ← v + δv,   q ← q ⊗ [1, δq],   b_a ← b_a + δb_a,   b_g ← b_g + δb_g")
h("3.4 Initialisering", 2)
bullets([
    ("Posisjon og hastighet:", "fra første gyldige epoke der bilen kjører (se 4.2)."),
    ("Rull og stamp:", "fra retningen til tyngdekraften i akselerometeret (snitt over ±1 s)."),
    ("Kurs:", "fra retningen til hastighetsvektoren, atan2(v_øst, v_nord)."),
    ("Bias:", "null."),
])
h("3.5 Filterets parametre", 2)
table(["Parameter", "Verdi", "Inngår i"], [
    ["aNoiseSigma_mps2", "0,5 m/s²", "R_w: hvit støy akselerometer (σ_a)"],
    ["wNoiseSigma_rps", "0,1 °/s", "R_w: hvit støy gyro (σ_g)"],
    ["aMarkovSigma_mps2", "0,1 m/s²", "R_w: akselerometerbias (σ_ba)"],
    ["aMarkovTau_s", "100 s", "F og R_w: korrelasjonstid akselerometerbias"],
    ["wMarkovSigma_rps", "0,015 °/s", "R_w: gyrobias (σ_bg)"],
    ["wMarkovTau_s", "50 s", "F og R_w: korrelasjonstid gyrobias"],
    ["pErrSigma_Init_m", "10 m", "P₀: posisjon"],
    ["vErrSigma_Init_mps", "1,0 m/s", "P₀: hastighet"],
    ["attErrSigma_Init_rad", "20°", "P₀: rull og stamp"],
    ["hdgErrSigma_Init_rad", "90°", "P₀: kurs"],
    ["aBiasSigma_Init_mps2", "0,1 g", "P₀: akselerometerbias"],
    ["wBiasSigma_Init_rps", "1 °/s", "P₀: gyrobias"],
], widths=[4.6, 2.6, 8.8], mono_first=True)
p("Disse er de samme i alle stegene. IMU-parametrene er ikke tilpasset per telefon. Det som endres fra steg til steg er "
  "måleoppdateringen: hva y, H og R inneholder, og hvilke ekstra tilstander som estimeres sammen med de 15.")
h("3.6 Oversikt: hva hvert steg endrer i filteret", 2)
table(["Steg", "Tilstandsvektor", "Måling y og H", "Målestøy R", "Utenfor filteret"], [
    ["1. Løst koblet", "15", "WLS-posisjon og Doppler-hastighet (6), H = [I 0]", "Fast, med myk port på d²", "Uteliggerfilter på WLS, ZUPT"],
    ["2. Tett koblet", "15 (+ klokker som hjelpeparametre)", "Pseudoavstand og Doppler per satellitt (40–60 rader)", "Per måling: signaltype, C/N0, telefonens usikkerhet; robust oppblåsing", "–"],
    ["3. Fase", "15 + ambiguiteter", "+ fase per satellitt", "0,02 m", "Deteksjon av fasebrudd"],
    ["4. Klokketilstander", "15 + ISB + ambiguiteter", "ISB-kolonner; fasen deler klokke med koden", "Uendret", "Sikring mot klokkehopp"],
    ["5. Basestasjon", "Uendret", "Pseudoavstanden korrigeres før den går inn", "Uendret", "Korreksjon fra NOAA-stasjon"],
    ["6. Fortegn på fase", "Uendret", "Fasen snus for fem telefoner", "Uendret", "–"],
    ["7. To runder", "Uendret", "Avvikende målinger fjernes før andre gjennomkjøring", "Uendret", "Filteret kjøres to ganger"],
], widths=[2.6, 2.9, 4.4, 3.4, 2.9], size=9)

# ---------------------------------------------------------------------------------------------
h("4. Steg 1: løst koblet filter")
h("4.1 Måleoppdateringen", 2)
p("Filteret får én måling per sekund med seks komponenter: telefonens ferdige WLS-posisjon og en hastighet regnet ut fra Doppler.")
eq("y = [ C_e→n · (r_WLS − r̂) ;  v_Doppler − v̂ ]        (6 × 1)")
eq("H = [ I₆  0 ]        (6 × 15)")
eq("R = diag(5², 5², 10², 0,3², 0,3², 0,5²)        (m² og (m/s)²)")
p("Tre tillegg til standardoppdateringen:")
bullets([
    ("Myk innovasjonsport:", "d² = yᵀ·S⁻¹·y regnes ut. Hvis d² > 40 (measGateChi2), skaleres R opp med d²/40 før K regnes ut. "
     "Målingen bidrar fortsatt, men mindre jo mer den avviker. En hard port (forkast målingen) ble prøvd først og ga voldsomme "
     "hopp når en rekke avviste målinger til slutt slapp gjennom."),
    ("Stillstand (ZUPT):", "når bilen står stille, settes v_Doppler = 0 og hastighetsdelen av R til 0,05² (m/s)²."),
    ("Uteliggere:", "epoker der WLS-posisjonen er grovt feil, gis ikke til filteret (se under)."),
])
h("4.2 Forbehandling (sdc2023.prepare)", 2)
bullets([
    ("IMU:", "UncalAccel og UncalGyro med telefonens rapporterte bias trukket fra. Gyro interpoleres til akselerometerets tidspunkter."),
    ("Ramme:", "telefonens akser roteres til bilens ramme (forover, høyre, ned). Nivellering: snittet av spesifikk kraft over turen "
     "er tyngdekraften. Kurs: den vinkelen (0–359°) der horisontal akselerasjon korrelerer best med endringen i Doppler-fart."),
    ("Doppler-hastighet:", "minste kvadraters løsning per epoke fra PseudorangeRate + SvClockDrift, med satellitter som har "
     "C/N0 ≥ 20 dB-Hz og rapportert usikkerhet < 1,0 m/s, minst 6 satellitter, og én runde med utkastelse (3 × MAD, minst 0,3 m/s)."),
    ("Uteliggere i WLS:", "epoker der WLS-posisjonen avviker mer enn max(25 m, 8 × MAD) fra medianen i et vindu på 7 epoker."),
    ("Start:", "første epoke der Doppler-farten (median over 3 epoker) er minst 3 m/s og WLS-posisjonen er gyldig."),
    ("Stillstand:", "Doppler-fart (median over 3 epoker) under 0,3 m/s."),
    ("Doppler-forsinkelse:", "på Mi 8 er Doppler-hastigheten ca. 0,25 s gammel, funnet ved krysskorrelasjon mot fasithastigheten. "
     "Det korrigeres (DOPPLER_LAG_S = {\"mi8\": −0,25})."),
])
h("4.3 Feil som ble rettet i filteret", 2)
bullets([
    ("Målematrisen:", "Configure() satte H[0:5,0:5] = I i stedet for H[0:6,0:6] = I, så rad 5 (vertikal hastighet) var null og "
     "Doppler ble aldri brukt til å korrigere hastigheten nedover. Rettingen ga median høydefeil 5,02 → 3,74 m."),
    ("ApplyCorrection():", "tilstandskorreksjonen er skilt ut av MeasUpdate() slik at det tett koblede filteret kan bruke den."),
])
h("4.4 Parametre og resultat", 2)
table(["Parameter", "Verdi", "Betydning"], [
    ["rNoiseSigma_NE_m", "5,0", "R: WLS-posisjon horisontalt (m). Filterets egen standard er 3,0"],
    ["rNoiseSigma_D_m", "10,0", "R: WLS-posisjon vertikalt (m). Standard 6,0"],
    ["vNoiseSigma_NE_mps", "0,3", "R: Doppler-hastighet horisontalt (m/s). Standard 0,5"],
    ["vNoiseSigma_D_mps", "0,5", "R: Doppler-hastighet vertikalt (m/s). Standard 1,0"],
    ["measGateChi2", "40", "Terskel for myk nedvekting (6 frihetsgrader)"],
    ["ZUPT_V_NOISE_MPS", "0,05", "R under stillstand (m/s)"],
    ["ZUPT_SPEED_MPS", "0,3", "Fart under dette regnes som stillstand (m/s)"],
    ["MIN_START_SPEED_MPS", "3,0", "Minste fart for å starte filteret (m/s)"],
    ["T_SKIP_S", "10", "Sekunder etter start som ikke evalueres"],
], widths=[4.6, 1.8, 9.6], mono_first=True)
p("Resultat, alle 156 turer: WLS 4,51 m → løst koblet 3,59 m (samlet over alle epoker); median per tur 3,84 → 3,03 m. "
  "Feilrettingene ga 3,46 → 3,37 m i median, og korreksjonen av Doppler-forsinkelsen videre ned (Mi 8 alene 3,61 → 2,64 m).")
p("Begrensning: en WLS-posisjon er en blanding av alle satellittene. Filteret kan jevne ut rask støy, men én satellitt med "
  "flerveisfeil kan ikke lukes ut i etterkant.")

# ---------------------------------------------------------------------------------------------
h("5. Steg 2: tett koblet filter")
p("Fil: sdc2023_ekf/sdc2023_tc.py. Tidsoppdateringen er uendret. Måleoppdateringen er skrevet på nytt: filteret får én "
  "pseudoavstand og én Doppler-måling per satellitt, og kan vekte ned akkurat de satellittene som ikke passer med det IMU-en forventer.")
h("5.1 Målemodell", 2)
p("For satellitt i med siktlinjevektor u_i (fra mottaker mot satellitt, i NED):")
eq("ρ_i = RawPseudorange + SvClockBias − Ionosfære − Troposfære − Isrb")
eq("y_ρ,i = ρ_i − (|r_sat,i − r̂| + Sagnac_i) − klokke")
eq("H_ρ,i = [ −u_iᵀ   0   0   0   0 ]        (rad mot δr)")
eq("y_D,i = (PseudorangeRate + SvClockDrift) − u_iᵀ·(v_sat,i − v̂) − klokkedrift")
eq("H_D,i = [ 0   −u_iᵀ   0   0   0 ]        (rad mot δv)")
p("Utvalg: C/N0 ≥ 20 dB-Hz, høydevinkel ≥ 10°, rapportert usikkerhet < 50 m (pseudoavstand) og < 1 m/s (Doppler). "
  "På Mi 8 sammenlignes Doppler med filterets hastighet 0,25 s tidligere, og satellitten flyttes tilsvarende.")
h("5.2 Klokken som hjelpeparameter", 2)
p("Mottakerklokken er ukjent og ulik for hver signaltype, og klokkedriften er ukjent. I dette steget legges de ikke inn som "
  "tilstander. I stedet utvides oppdateringen midlertidig med g hjelpeparametre med svært stor forhåndsvarians:")
eq("P_a = blokkdiag(P, 10¹⁰ · I_g),   H_a = [ H   G ]")
p("der G har en ener i kolonnen for den klokken målingen inneholder. Standardligningene i 3.3 brukes på P_a og H_a, og bare de "
  "15 første tilstandene og deres kovarians beholdes. Det tilsvarer å løse klokkene på nytt i hver epoke.")
h("5.3 Målestøy R", 2)
p("R er diagonal. Standardavviket for en pseudoavstand er satt sammen av tre ledd:")
eq("σ_ρ² = (σ_signal · 10^(max(35 − C/N0, 0)/20))² + (prUncGain · RawPseudorangeUncertainty)²")
table(["Signal", "σ_signal (m)"], [
    ["GPS L5, QZSS L5", "2,0"], ["Galileo E5a, BeiDou B2a", "2,5"], ["Galileo E1", "3,0"],
    ["GPS L1, QZSS L1, BeiDou B1", "4,0"], ["GLONASS G1", "9,0"], ["Andre", "6,0"],
], widths=[6.0, 3.5])
p("Verdiene er målt som robust standardavvik av residualene mot fasit (Pixel 5). Telefonens egen usikkerhet forutsier den "
  "faktiske feilen bedre enn både signalstyrke og høydevinkel. Doppler: σ_D = 0,15 m/s (Mi 8: 0,5 m/s) ganget med samme C/N0-faktor.")
h("5.4 Robust måleoppdatering", 2)
p("Måleoppdateringen gjøres iterativt (robust_solve, inntil 3 runder). Etter hver runde regnes normalisert avvik etter "
  "oppdatering for hver måling, og R blåses opp for de som avviker:")
eq("t_i = | y_i − (H_a · δx)_i | / σ_i")
eq("skala = max(1,  1,4826 · median(t))")
eq("R_ii = σ_i² · (t_i / (k · skala))²   hvis t_i > k · skala,   ellers σ_i²        (k = robustK = 1,0)")
bullets([
    "Nedvektingen er myk: ingen måling forkastes helt.",
    "Skalaen gjør at ingen vektes ned hvis alle målingene avviker som gruppe. Da er det filteret som tar feil, ikke satellittene, "
    "og filteret kan ikke låse seg ute fra målingene.",
    "Strengere terskel var bedre: robustK 3 / 2 / 1,5 / 1,0 ga median 2,87 / 2,78 / 2,60 / 2,52 m på 71 turer.",
    "Stillstand legges inn som tre ekstra rader (H mot δv, y = −v̂, σ = 0,05 m/s) som ikke kan vektes ned.",
])
p("Resultat (71 turer, median per tur): løst koblet 2,97 → tett koblet 2,59 → med vekting etter telefonens usikkerhet 2,47 m.")

# ---------------------------------------------------------------------------------------------
h("6. Steg 3: bærebølgefase som nye tilstander")
p("Fasen (AccumulatedDeltaRangeMeters) måler avstanden til satellitten med millimeterstøy, men med et ukjent konstant tillegg "
  "(ambiguiteten) som varer så lenge mottakeren følger signalet uten brudd. Kontroll mot fasit viste at endringen i fasen fra "
  "sekund til sekund er nøyaktig til 5–10 mm.")
h("6.1 Utvidet tilstandsvektor", 2)
p("Én ambiguitet B_j (i meter, flyttall) per satellitt og signal legges til de 15 tilstandene (klassen PhaseStates):")
eq("x = [ δx₁₅ ;  B ],        P = [ P_nn  P_nb ;  P_nbᵀ  P_bb ]")
p("Tidsoppdatering av de nye blokkene. Ambiguitetene er konstante, så bare krysskovariansen følger navigasjonstilstandene:")
eq("P_nb ← Φ · P_nb        (hvert IMU-steg)")
eq("P_bb ← P_bb + q_B² · Δt · I        (hver epoke,  q_B = ambQ_m = 0,001 m/√s)")
p("Prosesstøyen q_B dekker langsom drift i atmosfære og satellittbane, som fasen ellers ville tolket som bevegelse. "
  "0,005 / 0,001 / 0,0003 ga median 2,11 / 2,08 / 2,13 m.")
h("6.2 Målemodell", 2)
eq("φ_j = ADR + SvClockBias + Ionosfære − Troposfære        (ionosfæren har motsatt fortegn av pseudoavstanden)")
eq("y_φ,j = φ_j − (|r_sat − r̂| + Sagnac) − B̂_j − faseklokke")
eq("H_φ,j = [ −u_jᵀ  0 … 0  |  0 … 1 … 0 ]        (ener i kolonnen for B_j)")
eq("σ_φ = 0,02 m · 10^(max(35 − C/N0, 0)/20)")
p("Pseudoavstand, Doppler og fase oppdateres samlet i én robust oppdatering på den utvidede tilstandsvektoren.")
h("6.3 Start og nullstilling av en ambiguitet", 2)
p("En ny ambiguitet får startverdi φ minus anslått klokke, og varians 30² m². Den fjernes og startes på nytt når:")
bullets([
    "tilstandsflagget ikke er gyldig (bit 0) eller viser nullstilling eller brudd (bit 1 og 2),",
    "det mangler en epoke (mer enn 1,5 s siden forrige måling),",
    "endringen i fasen avviker mer enn 1,0 m fra det Doppler tilsier (slipThresh_m),",
    "målingen måtte vektes ned mer enn 100 ganger i den robuste oppdateringen (trolig et uoppdaget brudd).",
])
p("Ingen heltallsløsning. På Pixel 5 nullstilles i snitt to ambiguiteter per sekund, så kontinuiteten i fasen er det som begrenser.")
p("Resultat: median per tur 2,47 → 2,28 m (71 turer); samlet over alle epoker 2,91 → 2,70 m. Alle 156 turer: 2,75 m.")

# ---------------------------------------------------------------------------------------------
h("7. Steg 4: klokken inn i tilstandsvektoren")
p("I steg 2 og 3 løste filteret en ny, fri klokke for hver signaltype hvert sekund: i snitt 5,1 hjelpeparametre fra 29 "
  "pseudoavstander, pluss egne faseklokker. Informasjonen om at forskyvningen mellom signaltypene er konstant, ble kastet "
  "hvert sekund. Ideen er hentet fra Suzukis åpne kode.")
h("7.1 Endringen i filteret", 2)
eq("x = [ δx₁₅ ;  ISB ;  B ]        (ISB: én forskyvning per signaltype, først i PhaseStates)")
eq("y_ρ,i = ρ_i − avstand_i − ISB̂_s(i) − klokke        (én felles klokke som hjelpeparameter)")
eq("H_ρ,i = [ −u_iᵀ  0 … 0  |  e_s(i)  |  0 ]")
eq("P_ISB ← P_ISB + q_ISB² · Δt · I        (q_ISB = isbQ_m = 0,01 m/√s;  startvarians 30² m²)")
p("I tillegg bruker fasen den samme klokkeparameteren som pseudoavstanden (sharedPhaseClock). Ambiguitetene tar opp de "
  "konstante forskjellene mellom fase og kode. Antall klokkeparametre per epoke går fra ca. 10 til 2 (klokke og klokkedrift).")
p("Gevinsten kommer av de to sammen; ISB-tilstandene alene ga ingenting.")
h("7.2 Sikringer", 2)
p("Uten sikringer sporet 3 av 52 turer av (85–650 m):")
bullets([
    ("isbGate_m = 20:", "i epoker der signaltypene spriker mer enn 20 m (mottakerklokken hopper; sett 78 ganger på én Pixel 6 Pro-tur), "
     "brukes fri klokke per signaltype som i steg 2."),
    ("phClkJump_m = 5:", "hopper klokken i pseudoavstanden uten at fasen følger med, flyttes alle ambiguitetene tilsvarende, og "
     "deres felles varians økes med 5² m²."),
    ("NO_SHARED_PHASE_CLOCK:", "sm-a205u, sm-a217m, sm-a505g, sm-a505u, sm-a600t, samsunga325g, sm-a325f og samsunga32 bruker "
     "aldri felles faseklokke (på samsunga325g ga det 2,68 → 4,77 m)."),
])
p("Resultat, alle 156 turer: samlet 2,75 → 2,37 m, snitt per tur 2,49 → 2,12 m. Bedre på 139 turer, verre med mer enn 0,3 m på 2. "
  "Kaggle: 3,600 → 3,132 privat.")

# ---------------------------------------------------------------------------------------------
h("8. Steg 5: basestasjon (DGNSS)")
p("Fil: sdc2023_ekf/dgnss.py. En fast stasjon med kjent posisjon måler de samme satellittene. Forskjellen mellom det den måler "
  "og det den burde måle er feilen i satellittbane, satellittklokke og atmosfæremodell. Telefonen noen mil unna har nesten samme "
  "feil, og den trekkes fra telefonens pseudoavstander. Feil som oppstår lokalt (flerveis, mottakerstøy) rettes ikke.")
h("8.1 Metode", 2)
bullets([
    ("Korreksjon ved basen:", "eps = P_base + SvClockBias − (avstand + Sagnac) − Ionosfære − Troposfære. Satellittposisjon, -klokke og "
     "modellverdier hentes fra telefonens device_gnss.csv, per satellitt og signal, og interpoleres på sendetidspunktet."),
    ("Basens egne ledd fjernes:", "en konstant per signaltype (median over turen) og medianen over alle satellitter per epoke (basens klokke)."),
    ("Glatting:", "glidende snitt over 150 s per satellitt og signal. Verdier over 30 m forkastes."),
    ("Bruk:", "korreksjonen interpoleres til telefonens tidspunkter og trekkes fra prc. Målinger uten korreksjon beholdes ukorrigert."),
])
h("8.2 Data", 2)
table(["", ""], [
    ["Kilde", "NOAA CORS, https://geodesy.noaa.gov/corsdata/rinex/ÅÅÅÅ/DDD/ssss/ (RINEX 2.11, Hatanaka-komprimert, 30 s)"],
    ["Stasjoner", "SLAC (Stanford) for turer nord for 36° N; VDCY (Los Angeles) for turer sør for 36° N"],
    ["Koordinater", "ITRF2014 ved 2010,0 pluss hastighet, flyttet til turens dato (NOAA coord_14). Koordinatene i RINEX-hodet er NAD83 og ligger ca. 1,9 m unna"],
    ["Signaler", "GPS L1 (C1) og L5 (C5), Galileo E1 og E5a, GLONASS G1. Filene inneholder ikke BeiDou eller QZSS"],
    ["Lagring", "basestasjon/<stasjon>/ (ca. 1,4 MB per døgn); korreksjon per tur i sdc2023_cache_dgnss/"],
    ["Mangler", "SLAC har ingen fil for 27. juli 2021 (én treningstur, tre telefoner)"],
], widths=[3.0, 13.0])
h("8.3 Feilen i første forsøk", 2)
p("Et tidligere forsøk (dgnss_corr.py) ga en uforklart skjevhet på ca. 1,2 m. Årsaken var at SvClockBiasMeters er ulik for L1 "
  "og L5 på samme satellitt (0,4–2,6 m, fordi den inneholder satellittens signalforsinkelse), mens koden brukte én verdi per "
  "satellitt hos basen. I tillegg ble satellittposisjonen hentet på mottakstidspunktet uten hensyn til basens klokkefeil.")
h("8.4 Dekning og tetthet", 2)
p("83 % av målingene filteret bruker har korreksjon. BeiDou og QZSS (10 % av målingene) har ingen, og forklarer hvorfor "
  "gevinsten er minst på Mi 8 og Samsung. Tetthet og glatting betyr lite: basedata hvert 30. / 60. / 120. sekund ga "
  "1,69 / 1,71 / 1,73 m, og glatting fra 0 til 600 s ga 1,67–1,70 m (51 turer, første 10 min).")
p("Resultat, 153 turer: samlet 2,38 → 1,57 m (P50 1,46 → 0,89), snitt per tur 2,14 → 1,51 m. Bedre på 119 turer. "
  "Kaggle: 3,132 → 2,406 privat.")

# ---------------------------------------------------------------------------------------------
h("9. Steg 6: fortegn på bærebølgefasen per telefon")
p("For hver telefonmodell i trenings- og testsettet er endringen i fasen sammenlignet med Doppler, med riktig og med snudd fortegn:")
table(["Telefon", "GPS/Galileo-fase", "GLONASS-fase", "Tiltak"], [
    ["sm-a205u, sm-a217m, sm-a505g, sm-a505u, sm-a600t", "Snudd fortegn (100 %)", "Ubrukelig (ca. 38 % stemmer)", "Fortegnet snus; GLONASS-fase brukes ikke"],
    ["sm-s908b, samsungs22ultra", "Riktig", "Ubrukelig (34 % stemmer)", "GLONASS-fase brukes ikke"],
    ["sm-g988b, samsungs21ultra, sm-g955f", "Riktig", "Riktig", "Ingen"],
    ["sm-a226b, sm-a325f, samsunga32, samsunga325g", "Riktig", "Riktig eller finnes ikke", "Ingen (men ikke felles faseklokke, se kap. 7)"],
    ["Pixel (alle), Mi 8", "Riktig", "Riktig", "Ingen"],
], widths=[5.2, 3.3, 3.6, 4.0])
p("Dette er de samme telefonene som Suzuki særbehandler. Effekt med basestasjon: sm-a600t 5,79 → 3,53 m, sm-a205u 3,09 → 2,55, "
  "sm-a505g 3,43 → 3,12, sm-a217m 2,75 → 2,78 (én tur hver). Kaggle: 2,406 → 2,372 privat (3 av 40 turer endret).")

# ---------------------------------------------------------------------------------------------
h("10. Steg 7: to runder med siling")
p("Etter en full gjennomkjøring sammenlignes hver måling med løsningen (tc.residuals). Pseudoavstander som avviker mer enn 5 m "
  "og Doppler som avviker mer enn 1 m/s fjernes (tc.prefilter), og filteret kjøres på nytt på de gjenværende målingene. "
  "Mottakerklokken (median per epoke) og en fast forskyvning per signaltype trekkes fra før sammenligningen. I epoker der over "
  "halvparten av målingene avviker, fjernes ingenting.")
table(["Terskel (pseudoavstand / Doppler)", "Score samlet", "Snitt per tur", "Fjernet"], [
    ["Én runde", "1,68", "1,46", "–"],
    ["20 m / 3 m/s (Suzuki)", "1,66", "1,45", "1,2 %"],
    ["10 m / 3 m/s", "1,61", "1,39", "3,3 %"],
    ["5 m / 1 m/s (valgt)", "1,55", "1,36", "7,7 %"],
    ["4 m / 1 m/s", "1,55", "1,38", "9,2 %"],
    ["3 m / 0,5 m/s", "1,60", "1,42", "10,4 %"],
    ["Bare pseudoavstand 5 m", "1,55", "1,38", "7,7 %"],
    ["Bare Doppler 0,5 m/s", "1,68", "1,48", "3,6 %"],
    ["Tre runder, 5 m / 1 m/s", "1,56", "1,36", "–"],
], widths=[6.0, 2.6, 2.6, 2.2])
p("(52 turer, første 10 min, med basestasjon.) Gevinsten kommer fra pseudoavstandene, og en tredje runde gir ikke mer. "
  "Kaggle: 2,372 → 1,797 privat og 1,841 → 1,748 offentlig. To runder dobler kjøretiden.")
if TWO:
    p(f"Alle 156 treningsturer, hele turen, med basestasjon: samlet {TWO['score1']} → {TWO['score']} m, snitt per tur "
      f"{TWO['mean1']} → {TWO['mean']} m, median per tur {TWO['median1']} → {TWO['median']} m. {TWO['better']}")

# ---------------------------------------------------------------------------------------------
h("11. Innsendingsfilen til Kaggle")
p("Fil: sdc2023_ekf/make_submission.py. Kaggle krever en posisjon for hver epoke i hele turen, også før bilen kjører. "
  "Per epoke brukes den første løsningen som finnes:")
bullets([
    ("1. Tett koblet filter", "(med basestasjon når --base er gitt). 95,5 % av epokene."),
    ("2. Løst koblet filter.", ""),
    ("3. Reserveløsning:", "WLS glattet med Doppler. Forskjellen mellom WLS og integrert Doppler-hastighet skal være nesten konstant; "
     "medianen av den over 121 s gir en rolig posisjon, og WLS-punkter mer enn 20 m fra medianen tas ikke med."),
])
bullets([
    ("Divergenskontroll:", "filterløsningen forkastes bare der den ligger mer enn 50 m fra reserveløsningen i median over 31 s."),
    ("Enkeltpigger:", "despike() fjerner punkter som avviker mer enn 30 m fra naboene."),
    ("Alias:", "xiaomimi8 i testsettet er samme telefon som mi8."),
])
code("python sdc2023_ekf/make_submission.py --base --name submission_base3")
p("Innsendingsfilene ligger i sdc2023_ekf/kaggle/. Hjelpefiler og logger ligger i kaggle/logg/ og skal ikke lastes opp.")

# ---------------------------------------------------------------------------------------------
h("12. Komplett parameterliste, tett koblet filter")
p("DEFAULT_PARAMS_TC i sdc2023_tc.py, slik de står nå:")
table(["Parameter", "Verdi", "Betydning"], [
    ["prScale", "1,0", "Felles faktor på pseudoavstandsstøyen"],
    ["dopSigma_mps", "0,15", "Doppler-støy per satellitt ved godt signal (Mi 8: 0,5)"],
    ["cn0Ref_dbhz", "35", "Under dette økes støyen: × 10^((35 − C/N0)/20)"],
    ["elMin_deg", "10", "Høydevinkelmaske"],
    ["cn0Min_dbhz", "20", "Laveste signalstyrke som brukes"],
    ["robustK", "1,0", "Terskel for nedvekting, i sigma"],
    ["robustIter", "3", "Antall runder i den robuste oppdateringen"],
    ["prUncGain", "1,0", "Vekt på telefonens rapporterte usikkerhet i pseudoavstand"],
    ["dopUncGain", "0,0", "Tilsvarende for Doppler (av)"],
    ["useCode / useDoppler / usePhase", "på", "Hvilke måletyper som brukes"],
    ["phSigma_m", "0,02", "Fasestøy (m)"],
    ["ambQ_m", "0,001", "Prosesstøy på ambiguitetene (m/√s)"],
    ["ambInitSigma_m", "30", "Startusikkerhet for en ny ambiguitet (m)"],
    ["slipThresh_m", "1,0", "Fasebrudd hvis faseendring avviker mer enn dette fra Doppler"],
    ["isbStates", "på", "Forskyvning per signaltype som tilstand"],
    ["isbQ_m", "0,01", "Prosesstøy på forskyvningene (m/√s)"],
    ["isbInitSigma_m", "30", "Startusikkerhet for en ny signaltype (m)"],
    ["sharedPhaseClock", "på", "Fasen deler klokke med pseudoavstanden"],
    ["isbGate_m", "20", "Sprik mellom signaltyper som gir fri klokke per type i epoken"],
    ["phClkJump_m", "5", "Avvik mellom fase- og kodeklokke som regnes som klokkehopp"],
    ["nPass", "2", "Antall gjennomkjøringer"],
    ["prefilterP_m", "5,0", "Siling av pseudoavstand mot forrige runde (m)"],
    ["prefilterD_mps", "1,0", "Siling av Doppler mot forrige runde (m/s)"],
], widths=[5.2, 1.8, 9.0], mono_first=True)
p("Tabeller per telefon:")
table(["Navn", "Innhold"], [
    ["DOPPLER_LAG_S", "mi8: −0,25 s"],
    ["DOP_SIGMA_BY_PHONE", "mi8: 0,5 m/s"],
    ["PHASE_FLIP", "sm-a205u, sm-a217m, sm-a505g, sm-a505u, sm-a600t"],
    ["NO_GLO_PHASE", "PHASE_FLIP + sm-s908b, samsungs22ultra"],
    ["NO_SHARED_PHASE_CLOCK", "PHASE_FLIP + samsunga325g, sm-a325f, samsunga32"],
    ["PHONE_ALIAS", "xiaomimi8 → mi8"],
], widths=[5.2, 10.8], mono_first=True)
p("Basestasjon (dgnss.py) og innsending (make_submission.py):")
table(["Parameter", "Verdi", "Betydning"], [
    ["SMOOTH_S", "150", "Glatting av korreksjonen (s)"],
    ["MAX_AGE_S", "95", "Største avstand mellom baseepoker det interpoleres mellom (s)"],
    ["MAX_SAT_GAP_S", "1,5", "Største hull i telefonens data ved interpolasjon av satellittposisjon (s)"],
    ["station_for", "36° N", "Sør for dette brukes VDCY, ellers SLAC"],
    ["MAX_DEV_M / DEV_WIN", "50 / 31", "Divergenskontroll mot reserveløsningen (m / s)"],
    ["SMOOTH_WIN", "121", "Vindu for median av WLS minus integrert Doppler (s)"],
    ["WLS_OUTLIER_M", "20", "WLS-punkter lenger unna medianen brukes ikke (m)"],
], widths=[5.2, 1.8, 9.0], mono_first=True)

# ---------------------------------------------------------------------------------------------
h("13. Resultat per telefon")
p("Median per tur på treningssettet (m). Kolonnene med basestasjon er fra kjøringen på 153 turer.")
table(["Telefon", "Turer", "Tett + fase", "+ klokke", "+ base"], [
    ["mi8", "22", "2,26", "1,57", "1,34"], ["pixel4", "15", "1,60", "1,40", "0,92"], ["pixel4xl", "13", "1,93", "1,69", "1,27"],
    ["pixel5", "39", "2,35", "1,96", "1,20"], ["pixel5a", "4", "2,86", "2,33", "1,66"], ["pixel6pro", "15", "2,39", "1,99", "1,22"],
    ["pixel7pro", "14", "2,67", "2,21", "1,22"], ["sm-g988b", "13", "2,13", "1,77", "1,52"], ["sm-s908b", "7", "2,71", "2,24", "1,31"],
    ["Samsung A (9 turer, 7 modeller)", "9", "3,1–6,0", "2,7–5,9", "2,7–5,8"],
], widths=[6.0, 1.6, 2.6, 2.4, 2.4])

# ---------------------------------------------------------------------------------------------
h("14. Forsøk som ikke ga gevinst")
table(["Forsøk", "Resultat"], [
    ["Tidsforskyvning mellom IMU og GNSS", "Fant plausible forskyvninger per telefon (0,08–0,60 s), men ingen endring i score (2,84 m begge veier, 46 turer)"],
    ["RTKLIB (demo5) som posisjonskilde til filteret", "2,76 / 2,49 / 4,06 m mot 2,14 / 2,48 / 4,07 m med WLS på tre telefoner; ingen gevinst"],
    ["Statusflagg og flerveisindikator (Everett 2022, Suzuki)", "Flagger 0–2 % av målingene; device_gnss.csv er allerede silt av Google"],
    ["Første forsøk på basestasjon", "Dårligere, med 1,2 m skjevhet. Skyldtes feilen beskrevet i 8.3"],
    ["Glatting forover og bakover (Motooka lign. 21)", "2,75 → 2,82 m. Bakoverkjøringen alene var dårligere (3,05 m) og divergerte på minst én tur"],
    ["Høydebetingelse (Suzuki)", "Selv med fasithøyde: 2,64 → 2,59 m. Høydekart fra andre turer: 2,47 m (26 turer). Ikke tatt i bruk"],
    ["Strengere robust terskel (robustK 0,5)", "2,37 → 2,31 m samlet, men verste tur 5,9 → 9,9 m og dårligere på Samsung. Ikke tatt i bruk"],
    ["Tettere basedata", "Tettheten betyr 0,02–0,04 m per halvering. Åpne 1-sekunders data mangler L5/E5a"],
    ["Suzukis terskler for siling (20 m / 3 m/s)", "1,68 → 1,66 m; først strammere terskler hjalp (kap. 10)"],
    ["Tredje runde med siling", "Ingen gevinst utover to runder"],
], widths=[6.0, 10.0])

# ---------------------------------------------------------------------------------------------
h("15. Filer og kjøring")
table(["Fil", "Innhold"], [
    ["insgnss_tools/NavEKF15.py", "Selve filteret (15 tilstander). Endret: H-matrisen, myk port, ApplyCorrection()"],
    ["sdc2023_ekf/sdc2023.py", "Forbehandling, løst koblet filter (run_filter), evaluering mot fasit"],
    ["sdc2023_ekf/sdc2023_tc.py", "Tett koblet filter: prepare_sat, robust_solve, PhaseStates, phase_rows, sat_measurements, run_pass, residuals, prefilter, run_filter_tc"],
    ["sdc2023_ekf/dgnss.py", "Basestasjon: nedlasting, RINEX-leser, stasjonskoordinater, korreksjon, with_base()"],
    ["sdc2023_ekf/make_submission.py", "Lager innsendingsfil til Kaggle (--base, --name, --wls, --check N)"],
    ["sdc2023_ekf/score_all.py", "WLS, løst og tett koblet på alle 156 turer, delt i tuning og kontroll"],
    ["sdc2023_ekf/score_base.py", "Tett koblet med og uten basestasjon på alle turer"],
    ["sdc2023_ekf/pooled_score.py", "De tre måtene å regne score på"],
    ["sdc2023_ekf/test_navekf15_tc.py", "Én tur, med kart (navekf15_tc_map.html)"],
    ["sdc2023_ekf/make_map_viewer.py, export_arcgis.py", "Kartviser med turvelger og eksport til ArcGIS (viser eldre løsninger)"],
    ["suzuki/", "Suzukis åpne kode (gsdc2023, gtsam_gnss, MatRTKLIB), lest men ikke bygget"],
    ["*.py.bak i sdc2023_ekf/", "Sikkerhetskopier av sdc2023_tc.py før glatting, klokketilstander og to runder"],
], widths=[6.2, 9.8], mono_first=True)
p("Bruk i egen kode:")
code("import sdc2023 as sdc, sdc2023_tc as tc, dgnss\n"
     "P, S = tc.load_trip(root, trip, phone)\n"
     "S = dgnss.with_base(root, trip, phone, P, S, keep_uncorrected=True)   # valgfritt\n"
     "est = tc.run_filter_tc(P, S)            # to runder er standard; dict(nPass=1) gir én\n"
     "E = sdc.evaluate(P, est)                # E['score_ekf'], E['h_ekf']")
p("Tidligere oppførsel kan gjenskapes med parametre: isbStates=False og sharedPhaseClock=False (uten klokketilstander), "
  "usePhase=False (uten fase), nPass=1 (én runde). Basestasjonen brukes bare når with_base() kalles.")

# ---------------------------------------------------------------------------------------------
h("16. Kjente svakheter og åpne punkter")
bullets([
    ("Ikke lagret i git:", "ingen av endringene er lagt inn i versjonskontrollen ennå."),
    ("BeiDou og QZSS", "har ingen basekorreksjon (10 % av målingene)."),
    ("Samsung A-serien", "er fortsatt klart dårligst (2,7–5,8 m), og det er flere av dem i testsettet enn i treningssettet."),
    ("Avstand til vinnerne:", "ca. 0,9 m på Kaggle. Forskjeller som gjenstår mot Suzuki: samlet løsning over hele turen "
     "(faktorgraf) i stedet for et forovergående filter, stoppdeteksjon fra IMU, håndsatte innstillinger per tur, og heltallsfri "
     "men basekorrigert fase. Motooka bruker tett koblet DGNSS/INS med glatting forover og bakover."),
    ("Kursdrift ved stopp og sving:", "kursen er ikke observerbar når bilen står stille; en ikke-holonom betingelse er ikke lagt inn."),
    ("Kartviseren og ArcGIS-eksporten", "viser løsningene fra før klokketilstander og basestasjon."),
    ("Usikkerheten filteret rapporterer", "er for optimistisk, noe som trolig er grunnen til at glatting forover og bakover ikke hjalp."),
])
h("Kilder", 2)
bullets([
    "Motooka (2026), NAVIGATION: tett koblet DGNSS/INS for smarttelefon, vinner av GSDC 2023 (0,883 m privat).",
    "Suzuki (2024), ION GNSS+: «An Open-Source Factor Graph Optimization Package for GNSS and IMU Integration in Smartphones», "
    "github.com/taroz/gsdc2023 (0,928 m privat).",
    "Suzuki (2023), Sensors 23(3):1205: to-trinns optimalisering, vinner av GSDC 2022.",
    "Everett m.fl. (2022): filtrering av rå Android-målinger og RTKLIB for smarttelefon.",
    "NOAA CORS: basestasjonsdata og koordinater (geodesy.noaa.gov/corsdata).",
])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("lagret", OUT)
