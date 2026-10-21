"""
Tett koblet NavEKF15 for SDC2023: filteret far en maling per satellitt
(pseudoavstand + Doppler fra device_gnss.csv) i stedet for telefonens ferdige
WLS-posisjon og en ferdig utregnet Doppler-hastighet.

Hvorfor: en WLS-posisjon er allerede en blanding av alle satellittene, sa en
enkelt darlig satellitt (flerveis, skygget av bilen/bygg) kan ikke lukes ut i
etterkant. Her ser filteret hver satellitt for seg, sammen med det IMU-en
forventer, og kan vekte ned akkurat de som ikke passer.

Oppbygning:
  - prepare_sat():   leser satellittmalingene for en tur (cachet i sdc2023_cache_tc/)
  - robust_update(): Kalman-oppdatering med gradvis nedvekting av avvikende malinger
  - run_filter_tc(): kjorer NavEKF15 over turen (samme IMU-del som sdc2023.run_filter)

Mottakerens klokkefeil (ukjent, ulik for hver signaltype) og klokkedrift loses
ut i hver oppdatering som hjelpeparametere med "uendelig" forhandsusikkerhet,
sa de 15 tilstandene i NavEKF15 er uendret.
"""
import os

import numpy as np
import pandas as pd

import sdc2023 as sdc
from insgnss_tools.NavEKF15 import NavEKF15
import insgnss_tools.BasicKinematics as bk

C_MPS = 299792458.0
OMGE = 7.2921151467e-5  # jordrotasjon [rad/s]

# Typisk stoy (1 sigma, m) i pseudoavstanden per signaltype ved godt signal. Malt som
# robust standardavvik av residualene mot fasit (rtklib/pr_resid.py, pixel5):
# L5/E5a ~1.6-2.2 m, E1 ~2.5 m, L1 ~3.8 m, GLONASS ~8.6 m.
PR_SIGMA_M = {"GPS_L5_Q": 2.0, "GAL_E5A_Q": 2.5, "QZS_L5_Q": 2.0, "BDS_B2A_P": 2.5,
              "GAL_E1_C_P": 3.0, "GPS_L1_CA": 4.0, "QZS_L1_CA": 4.0, "BDS_B1_I": 4.0,
              "GLO_G1_CA": 9.0}
PR_SIGMA_DEFAULT_M = 6.0

# Doppler-stoy for telefonmodeller der Doppler er vesentlig darligere enn pa Pixel.
# mi8: Doppler er bade ~0.25 s forsinket (sdc2023.DOPPLER_LAG_S) og mer unoyaktig - med
# 0.15 m/s ble mi8 klart darligere (median 3.23 m) enn med 0.5 m/s (2.79 m).
DOP_SIGMA_BY_PHONE = {"mi8": 0.5}

DEFAULT_PARAMS_TC = dict(
    prScale=1.0,        # felles faktor pa pseudoavstand-stoyen. Var 2.0 (grov sikkerhetsmargin fordi
                        # flerveis-feilen henger igjen over mange sekunder) for hver maling ble vektet
                        # etter telefonens egen usikkerhet (prUncGain) - da trengs ikke marginen.
    dopSigma_mps=0.15,  # Doppler-stoy per satellitt (1 sigma) ved godt signal (se ogsa DOP_SIGMA_BY_PHONE)
    cn0Ref_dbhz=35.0,   # under dette signalnivaet okes stoyen: sigma *= 10^((cn0Ref - cn0)/20)
    elMin_deg=10.0,     # elevasjonsmaske
    cn0Min_dbhz=20.0,
    robustK=1.0,        # malinger som avviker mer enn robustK sigma fra de andre vektes ned.
                        # Strengere er bedre: median over 71 turer 2.87 / 2.78 / 2.60 / 2.52 m
                        # for robustK = 3 / 2 / 1.5 / 1.0
    robustIter=3,
    robustHard=False,   # True: malinger over robustK sigma fjernes helt (Motooka 2026, lign. 24: 4 sigma)
                        # i stedet for a vektes ned gradvis
    prUncGain=1.0,      # vekt etter telefonens egen usikkerhet (RawPseudorangeUncertaintyMeters):
                        # sigma^2 += (prUncGain * usikkerhet)^2. 0 = av. Usikkerheten forutsier den
                        # faktiske feilen bedre enn bade signalstyrke og elevasjon (rtklib/pr_resid.py).
                        # prUncGain=1 + prScale=1 ga median 2.39 m mot 2.48 m (71 turer, forste 600 s).
    dopUncGain=0.0,     # tilsvarende for Doppler (PseudorangeRateUncertaintyMetersPerSecond)
    useCode=True,
    useDoppler=True,
    # Baerebolgefase med en flyttalls-ambiguitet per satellitt og signal (se PhaseStates)
    usePhase=True,       # median 2.39 -> 2.08 m pa 71 turer (forste 600 s), bedre pa alle store telefongrupper
    phSigma_m=0.02,      # fasestoy (1 sigma). Malt mot fasit: 5-10 mm fra sekund til sekund (check_tdcp.py)
    ambQ_m=0.001,        # prosesstoy pa ambiguitetene (m per rot-sekund): dekker langsom drift i
                         # atmosfaere og satellittbane som fasen ellers ville tolket som bevegelse.
                         # 0.005 / 0.001 / 0.0003 ga median 2.11 / 2.08 / 2.13 m
    ambInitSigma_m=30.0, # startusikkerhet for en ny ambiguitet
    slipThresh_m=1.0,    # fasebrudd hvis endringen i fasen avviker mer enn dette fra Doppler
                         # (samme test og terskel som Motooka lign. 22 og Suzuki 2023)
    # Mottakerklokken. Uten disse loses en ny, fri klokke per signaltype i hver epoke (~5 ukjente av
    # ~29 pseudoavstander). Suzuki (gsdc2023, PseudorangeFactor_XC/ClockFactor_CCDD) regner i stedet
    # forskyvningen mellom signaltypene som konstant gjennom turen.
    # Alle 156 turer, hele turen, samlet P50/P95: 2.75 -> 2.37 m (P50 1.68 -> 1.44, P95 3.82 -> 3.29),
    # snitt per tur 2.49 -> 2.12 m. Gevinsten kommer av de to sammen; isbStates alene ga ingenting.
    isbStates=True,         # forskyvning per signaltype som tilstand (ved siden av ambiguitetene); da loses
                            # bare en felles klokke per epoke
    isbQ_m=0.01,            # prosesstoy pa forskyvningene (m per rot-sekund). 0.001 / 0.01 / 0.1 ga likt
    isbInitSigma_m=30.0,    # startusikkerhet nar en signaltype dukker opp forste gang
    sharedPhaseClock=True,  # fasen bruker samme klokke som pseudoavstanden (krever isbStates)
    # Flere runder (Suzuki, exobs_residuals.m): etter en gjennomkjoring sammenlignes hver maling med
    # losningen, malinger som avviker for mye fjernes, og filteret kjores pa nytt. Suzukis terskler
    # (20 m / 3 m/s) ga ingenting her; den myke nedvektingen tar allerede de groveste.
    # Alle 156 treningsturer, hele turen, med base: samlet 1.56 -> 1.51 m, median per tur 1.32 -> 1.24 m,
    # bedre pa 109 turer og darligere pa 47. Kaggle privat 2.372 -> 1.797.
    # KJENT SVAKHET: silingen stoler pa forste rundes losning ogsa der den er feil. Pa turer der filteret
    # bruker tid pa a finne seg til rette (f.eks. 2020-12-10-22-52-us-ca-sjc-c/pixel4xl, forste 5 min:
    # 2.74 m med en runde, 7.00 m med to; hele turen 0.89 -> 1.69 m) kastes da gode malinger, og andre
    # runde blir darligere enn forste. Forsokt retting som IKKE virket: ikke sil i epoker der forste rundes
    # horisontale posisjonsusikkerhet (est["P_ep"], 1 sigma) er over en terskel. 52 turer, hele turen, med
    # base, snitt / median per tur: en runde 1.48 / 1.32, to runder 1.41 / 1.23, terskel 0.5 m 1.44 / 1.30,
    # 1.0 m 1.41 / 1.26. Turen over reddes (1.69 -> 0.86 med 0.5 m), men like mye tapes pa de andre turene,
    # og pa Kaggle var bade 0.5 m og 1.0 m darligere enn uten (0.5 m mye darligere). Koden er tatt ut igjen.
    nPass=2,                # antall gjennomkjoringer. 52 turer, 600 s, med base: 1.68 -> 1.55 m; en tredje runde ga ikke mer
    prefilterP_m=5.0,       # pseudoavstander som avviker mer enn dette fra forrige rundes losning fjernes
    prefilterD_mps=1.0,     # tilsvarende for Doppler
    isbGate_m=20.0,         # spriker signaltypene mer enn dette i en epoke, brukes fri klokke per type der
    phClkJump_m=5.0,        # avvik mellom faseklokke og pseudoavstandsklokke som regnes som et klokkehopp
    # Dobbeltdifferensiert fase (Motooka 2026, lign. 4): fasen er forst korrigert med basens fase
    # (dgnss_phase.with_base_phase), og filteret loser en fri faseklokke per signaltype i hver epoke.
    # Det fjerner klokkene til bade telefon og base, som differensen mot en referansesatellitt.
    ddPhase=False,
)

# Telefoner der fasen ikke folger samme klokke som pseudoavstanden (Suzuki snur fortegnet pa fasen og
# legger til 1.117 m per sekund for disse, eller dropper fasen helt). Her brukes aldri felles faseklokke.
NO_SHARED_PHASE_CLOCK = {"sm-a205u", "sm-a217m", "sm-a505g", "sm-a505u", "sm-a600t",
                         "samsunga325g", "sm-a325f", "samsunga32"}

# Baerebolgefasen malt mot Doppler per telefonmodell (alle modeller i trening og test, 2026-10-07):
# pa disse fem har fasen motsatt fortegn (100 % av parene stemmer med snudd fortegn, 0 % uten).
# Samme liste som Suzuki snur (gnsslog2obs.m).
PHASE_FLIP = {"sm-a205u", "sm-a217m", "sm-a505g", "sm-a505u", "sm-a600t"}
# GLONASS-fasen stemmer bare med Doppler i 34-40 % av parene pa disse - den brukes ikke.
NO_GLO_PHASE = PHASE_FLIP | {"sm-s908b", "samsungs22ultra"}
PH_VER = 2  # versjon av fasefeltene i satellitt-cachen

SAT_COLS = [
    "utcTimeMillis", "SignalType", "Cn0DbHz", "SvElevationDegrees",
    "RawPseudorangeMeters", "RawPseudorangeUncertaintyMeters",
    "PseudorangeRateMetersPerSecond", "PseudorangeRateUncertaintyMetersPerSecond",
    "SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters",
    "SvVelocityXEcefMetersPerSecond", "SvVelocityYEcefMetersPerSecond", "SvVelocityZEcefMetersPerSecond",
    "SvClockBiasMeters", "SvClockDriftMetersPerSecond",
    "IsrbMeters", "IonosphericDelayMeters", "TroposphericDelayMeters",
    "Svid", "ConstellationType",
    "AccumulatedDeltaRangeMeters", "AccumulatedDeltaRangeState",
]


# --- Forbehandling ------------------------------------------------------------
def prepare_sat(data_dir, n_epochs):
    """Les satellittmalingene for en tur. Returnerer flate tabeller (en rad per satellitt
    og epoke) + ep_start, slik at radene for epoke k er [ep_start[k], ep_start[k+1])."""
    g = pd.read_csv(os.path.join(data_dir, "device_gnss.csv"), usecols=SAT_COLS)
    t_ms = np.sort(g["utcTimeMillis"].unique())
    assert len(t_ms) == n_epochs, "epokene stemmer ikke med sdc2023.prepare()"
    g["ep"] = np.searchsorted(t_ms, g["utcTimeMillis"].to_numpy())
    # Korrigert pseudoavstand: det som star igjen er geometrisk avstand + mottakerklokke (+ stoy)
    g["prc"] = (g["RawPseudorangeMeters"] + g["SvClockBiasMeters"] - g["IonosphericDelayMeters"]
                - g["TroposphericDelayMeters"] - g["IsrbMeters"].fillna(0.0))
    # Korrigert avstandsendring: geometrisk + mottakerens klokkedrift
    g["prrc"] = g["PseudorangeRateMetersPerSecond"] + g["SvClockDriftMetersPerSecond"]
    # Korrigert baerebolgefase (i meter): geometrisk avstand + mottakerklokke + ambiguitet.
    # Ionosfaeren virker med motsatt fortegn pa fasen i forhold til pseudoavstanden.
    phone = os.path.basename(os.path.normpath(data_dir))
    ph_sign = -1.0 if phone in PHASE_FLIP else 1.0
    g["phc"] = (ph_sign * g["AccumulatedDeltaRangeMeters"] + g["SvClockBiasMeters"] + g["IonosphericDelayMeters"]
                - g["TroposphericDelayMeters"])
    # Gyldig fase: tilstandsflagget sier gyldig (bit 0), ikke nullstilt (bit 1) og ikke brudd (bit 2)
    st = g["AccumulatedDeltaRangeState"].fillna(0).astype(int)
    g["ph_ok"] = (((st & 1) == 1) & ((st & 6) == 0) & np.isfinite(g["phc"]) & (g["AccumulatedDeltaRangeMeters"] != 0))
    if phone in NO_GLO_PHASE:
        g["ph_ok"] &= g["ConstellationType"] != 3
    sv_cols = SAT_COLS[8:14]
    ok = np.isfinite(g[sv_cols].to_numpy()).all(axis=1) & np.isfinite(g["Cn0DbHz"]) & np.isfinite(g["SvElevationDegrees"])
    g = g[ok].sort_values("ep", kind="stable")
    sig_names = sorted(g["SignalType"].unique())
    ep = g["ep"].to_numpy()
    return dict(
        ep_start=np.searchsorted(ep, np.arange(n_epochs + 1)),
        sig=g["SignalType"].map({s: i for i, s in enumerate(sig_names)}).to_numpy(),
        sig_names=np.array(sig_names),
        sv_pos=g[sv_cols[:3]].to_numpy(), sv_vel=g[sv_cols[3:]].to_numpy(),
        prc=g["prc"].to_numpy(), prrc=g["prrc"].to_numpy(),
        pr_unc=g["RawPseudorangeUncertaintyMeters"].to_numpy(),
        prr_unc=g["PseudorangeRateUncertaintyMetersPerSecond"].to_numpy(),
        cn0=g["Cn0DbHz"].to_numpy(), el=g["SvElevationDegrees"].to_numpy(),
        phc=g["phc"].to_numpy(), ph_ok=g["ph_ok"].to_numpy(), ph_ver=np.array(PH_VER),
        # entydig nummer per satellitt og signal (til ambiguitetstilstandene)
        sat_id=(g["SignalType"].map({s: i for i, s in enumerate(sig_names)}).to_numpy() * 100000
                + g["ConstellationType"].to_numpy().astype(int) * 1000 + g["Svid"].to_numpy().astype(int)))


def load_trip(root, trip, phone, cache_dir=None, cache_tc_dir=None):
    """Hent forbehandlet tur: IMU/WLS/fasit (sdc2023-cachen) + satellittmalinger (egen cache)."""
    cache_dir = cache_dir or os.path.join(sdc.REPO, "sdc2023_cache")
    # "tc2": cache-format med baerebolgefase (phc, ph_ok, sat_id). Den eldre mappen sdc2023_cache_tc brukes ikke lenger.
    cache_tc_dir = cache_tc_dir or os.path.join(sdc.REPO, "sdc2023_cache_tc2")
    P = sdc.prepare_cached(root, trip, phone, cache_dir)
    path = os.path.join(cache_tc_dir, f"{trip}__{phone}.npz")
    stale = False
    if os.path.exists(path) and phone in NO_GLO_PHASE:  # cache fra for fortegnet/GLONASS-fasen ble rettet
        with np.load(path) as d0:
            stale = "ph_ver" not in d0.files or int(d0["ph_ver"]) < PH_VER
    if stale or not os.path.exists(path):
        os.makedirs(cache_tc_dir, exist_ok=True)
        np.savez(path, **prepare_sat(os.path.join(root, trip, phone), len(P["t_gnss"])))
    d = np.load(path)
    S = {k: d[k] for k in d.files if k != "ph_ver"}
    S["phone"] = phone
    return P, S


# --- Maleoppdatering ----------------------------------------------------------
def robust_update(nav, y, H, sig, G, robust, k=3.0, n_iter=3, hard=False):
    """Kalman-oppdatering med gradvis nedvekting av malinger som ikke passer.

    y (m,)    innovasjon (malt - forventet)
    H (m,15)  malematrise mot NavEKF15-tilstandene
    sig (m,)  malestoy (1 sigma)
    G (m,g)   hvilken hjelpeparameter (klokkefeil per signaltype, klokkedrift) hver maling inneholder
    robust (m,) bool: malinger som kan vektes ned (ikke ZUPT o.l.)

    Hjelpeparametrene far forhandsvarians ~uendelig og estimeres pa nytt hver gang.
    Nedvektingen er myk (stoyen blases opp, malingen forkastes aldri helt), og terskelen
    skaleres etter hvor mye malingene spriker som gruppe: hvis ALLE ligger langt unna
    filterets forventning er det filteret som tar feil, ikke satellittene - da skal ingen
    vektes ned. Det hindrer at filteret laser seg ute fra malingene (jf. kommentaren om
    hard avvisning ved measGateChi2 i NavEKF15).
    Returnerer (antall malinger, antall nedvektet).
    """
    x, Pn, infl = robust_solve(nav.P, y, H, sig, G, robust, k, n_iter, hard)
    nav.P = Pn
    nav.ApplyCorrection(x)
    return len(y), int((infl > 1.0).sum())


def robust_solve(P, y, H, sig, G, robust, k=3.0, n_iter=3, hard=False):
    """Selve losningen bak robust_update(), for en vilkarlig tilstandsvektor (n = P.shape[0]).
    hard=True: malinger over terskelen fjernes (variansen blases opp 1e12 ganger) i stedet for gradvis.
    Returnerer (tilstandskorreksjon (n,), ny kovarians (n,n), oppblasing av variansen per maling)."""
    m, g = len(y), G.shape[1]
    n = P.shape[0]
    Pa = np.zeros((n + g, n + g))
    Pa[:n, :n] = P
    Pa[n:, n:] = np.eye(g) * 1e10
    Ha = np.hstack((H, G))
    infl = np.ones(m)  # oppblasing av variansen per maling
    PHt = Pa @ Ha.T
    HPHt = Ha @ PHt
    for it in range(n_iter + 1):
        R = sig**2 * infl
        K = PHt @ np.linalg.inv(HPHt + np.diag(R))
        xa = K @ y
        if it == n_iter:
            break
        t = np.abs(y - Ha @ xa) / sig  # normalisert avvik etter oppdatering
        scale = max(1.0, 1.4826 * np.median(t[robust])) if robust.any() else 1.0
        new = np.where(robust & (t > k * scale), 1e12 if hard else (t / (k * scale))**2, 1.0)
        if np.allclose(new, infl, rtol=0.05):
            break
        infl = new
    I_KH = np.eye(n + g) - K @ Ha
    Pn = I_KH @ Pa @ I_KH.T + (K * R) @ K.T
    return xa[:n], 0.5 * (Pn[:n, :n] + Pn[:n, :n].T), infl


class PhaseStates:
    """Ambiguitetstilstandene for baerebolgefasen: en per satellitt og signal (i meter),
    ved siden av de 15 tilstandene i NavEKF15.

    Fasen maler avstanden til satellitten med millimeterstoy, men med et ukjent konstant
    tillegg (ambiguiteten) som varer sa lenge mottakeren folger signalet uten brudd.
    Tilleggene estimeres som flyttall (ingen heltallslosning, som i Motooka 2026).
    Pbb er kovariansen mellom ambiguitetene, Pnb mellom navigasjonstilstandene og dem.

    Forst i vektoren kan det ligge n0 faste tilstander: forskyvningen i pseudoavstanden per
    signaltype (isbStates). De fjernes aldri; ambiguitetene kommer etter dem.
    """

    def __init__(self, n_fix=0, fix_var=0.0):
        self.n0 = n_fix
        self.fix_var = fix_var
        self.isb_init = np.zeros(n_fix, dtype=bool)  # har signaltypen fatt en startverdi?
        self.ids = -1 - np.arange(n_fix, dtype=np.int64)
        self.B = np.zeros(n_fix)
        self.Pbb = np.eye(n_fix) * fix_var
        self.Pnb = np.zeros((15, n_fix))
        self.last_ph = np.zeros(n_fix)
        self.last_prrc = np.zeros(n_fix)
        self.last_t = np.full(n_fix, -1e9)
        self.n_reset = 0

    def init_isb(self, s, value):
        """Startverdi for forskyvningen til signaltype s, med ny (stor) usikkerhet."""
        self.B[s] = value
        self.Pbb[s, :] = 0.0
        self.Pbb[:, s] = 0.0
        self.Pbb[s, s] = self.fix_var
        self.Pnb[:, s] = 0.0
        self.isb_init[s] = True

    def keep(self, j):
        """Behold ambiguitetene j (indekser blant ambiguitetene), i den rekkefolgen."""
        j = np.concatenate((np.arange(self.n0), self.n0 + np.asarray(j, dtype=int)))
        self.ids, self.B = self.ids[j], self.B[j]
        self.Pbb, self.Pnb = self.Pbb[np.ix_(j, j)], self.Pnb[:, j]
        self.last_ph, self.last_prrc, self.last_t = self.last_ph[j], self.last_prrc[j], self.last_t[j]

    def add(self, ids, B0, var):
        m0, k = len(self.B), len(ids)
        self.ids = np.concatenate((self.ids, ids))
        self.B = np.concatenate((self.B, B0))
        Pbb = np.zeros((m0 + k, m0 + k))
        Pbb[:m0, :m0] = self.Pbb
        Pbb[m0:, m0:] = np.eye(k) * var
        self.Pbb = Pbb
        self.Pnb = np.hstack((self.Pnb, np.zeros((15, k))))
        self.last_ph = np.concatenate((self.last_ph, np.zeros(k)))
        self.last_prrc = np.concatenate((self.last_prrc, np.zeros(k)))
        self.last_t = np.concatenate((self.last_t, np.full(k, -1e9)))
        self.n_reset += k


def phase_rows(S, geo, p, amb, t_now):
    """Oppdater settet av ambiguiteter for denne epoken (fjern satellitter med brudd eller som
    er borte, legg til nye) og bygg maleradene for fasen. Returnerer (y, H_nav, H_amb, sig, grp, n_grp)
    eller None. Radene i amb star etterpa i samme rekkefolge som satellittene med gyldig fase."""
    sl = geo["sl"]
    n0 = amb.n0
    shared = p["sharedPhaseClock"] and p["isbStates"]
    ids, ph, prrc, sigt = S["sat_id"][sl], S["phc"][sl], S["prrc"][sl], geo["sigt"]
    loc = np.where(geo["base"] & S["ph_ok"][sl] & np.isfinite(ph))[0]
    z = ph - (geo["rng"] + geo["sagnac"])  # = faseklokke + ambiguitet (+ stoy)

    # Hvilke ambiguiteter fortsetter? Krever maling forrige sekund og ingen fasebrudd.
    pos = {int(v): j for j, v in enumerate(amb.ids[n0:])}
    j_of = np.array([pos.get(int(ids[i]), -1) for i in loc], dtype=int)
    cont = j_of >= 0
    if cont.any():
        jc = n0 + j_of[cont]
        dt = t_now - amb.last_t[jc]
        fresh = (np.abs(dt) > 0.0) & (np.abs(dt) < 1.5)  # dt er negativ i bakoverkjoringen
        # endring i fasen mot det Doppler tilsier (begge inneholder mottakerens klokkedrift)
        dev = (ph[loc[cont]] - amb.last_ph[jc]) - 0.5 * (prrc[loc[cont]] + amb.last_prrc[jc]) * dt
        okd = fresh & np.isfinite(dev)
        if okd.sum() >= 3:
            dev = dev - np.median(dev[okd])
        slip = ~okd | (np.abs(dev) > p["slipThresh_m"])
        cont[np.where(cont)[0][slip]] = False
    amb.keep(j_of[cont])
    loc = np.concatenate((loc[cont], loc[~cont]))  # fortsettende forst, sa nye
    n_cont = int(cont.sum())
    new = loc[n_cont:]
    Bc = amb.B[n0:]  # ambiguitetene som fortsetter
    c_code = geo.get("c0") if shared else None  # klokken pseudoavstanden bruker i denne epoken
    if len(new):
        B0 = np.zeros(len(new))
        if shared:
            # en felles klokke for alle signaltyper: fra de som fortsetter, ellers fra pseudoavstanden
            c0 = np.median(z[loc[:n_cont]] - Bc) if n_cont else (c_code if c_code is not None else np.median(z[new]))
            B0 = z[new] - c0
        else:
            for s in np.unique(sigt[new]):
                m_new = sigt[new] == s
                m_old = sigt[loc[:n_cont]] == s
                # klokkeleddet anslas fra de som fortsetter (ellers fra de nye selv)
                c0 = np.median(z[loc[:n_cont]][m_old] - Bc[m_old]) if m_old.any() else np.median(z[new][m_new])
                B0[m_new] = z[new][m_new] - c0
        amb.add(ids[new].astype(np.int64), B0, p["ambInitSigma_m"]**2)
    amb.last_ph[n0:], amb.last_prrc[n0:], amb.last_t[n0:] = ph[loc], prrc[loc], t_now
    if len(loc) == 0:
        return None

    m = len(loc)
    r = z[loc] - amb.B[n0:]
    use = np.zeros(m, dtype=bool)
    grp = np.zeros(m, dtype=int)
    n_grp = 0
    if shared and c_code is not None:
        # samme klokkeparameter som pseudoavstanden (grp = -1, se update() i run_pass)
        r -= c_code
        # Hopper klokken i pseudoavstanden uten at fasen folger med, flyttes alle ambiguitetene
        # tilsvarende (med okt felles usikkerhet) i stedet for a la hoppet ga ut over posisjonen.
        d = np.median(r)
        if abs(d) > p["phClkJump_m"]:
            amb.B[n0:] += d
            amb.Pbb[n0:, n0:] += p["phClkJump_m"]**2
            r -= d
        use[:], grp[:] = True, -1
    elif shared:
        if m >= 2:
            r -= np.median(r)
            use[:], n_grp = True, 1
    else:
        for s in np.unique(sigt[loc]):
            i = np.where(sigt[loc] == s)[0]
            if len(i) < 2:  # en enslig fasemaling bestemmer bare sin egen klokke
                continue
            r[i] -= np.median(r[i])
            use[i], grp[i] = True, n_grp
            n_grp += 1
    if not use.any():
        return None
    H_nav = np.zeros((m, 15))
    H_nav[:, 0:3] = -geo["u_ned"][loc]
    H_amb = np.hstack((np.zeros((m, n0)), np.eye(m)))
    sig = p["phSigma_m"] * geo["cn0_fac"][loc]
    return r[use], H_nav[use], H_amb[use], sig[use], grp[use], n_grp


def sat_measurements(nav, S, k, p, sig_pr_by_type, dop_lag_s=0.0, v_lag_L=None, geo=None, vsign=1.0, state_at_lag=False,
                     isb=None):
    """Bygg innovasjon, malematrise og stoy for alle satellittene i epoke k, rundt filterets
    navaerende tilstand. Returnerer (y, H, sig, G) eller None hvis for fa malinger.

    dop_lag_s / v_lag_L: Doppler-malingen stemplet t gjelder egentlig tidspunktet t + dop_lag_s
    (se sdc2023.DOPPLER_LAG_S, mi8: -0.25 s). Da sammenlignes den med filterets hastighet pa
    det tidspunktet (v_lag_L), og satellittens posisjon/hastighet flyttes tilsvarende.

    vsign: +1 nar filteret kjores forover i tid, -1 bakover. Bakover er filterets hastighetstilstand
    den negative av bilens hastighet (se run_pass), sa fortegnet snus her.
    state_at_lag: filteret star allerede pa tidspunktet t + dop_lag_s (brukes i bakoverkjoringen,
    der Doppler-malingen legges inn nar filteret nar tidspunktet den gjelder for)."""
    a, b = S["ep_start"][k], S["ep_start"][k + 1]
    if b - a < 5:
        return None
    sl = slice(a, b)
    cn0, el, sigt = S["cn0"][sl], S["el"][sl], S["sig"][sl]
    base = (cn0 >= p["cn0Min_dbhz"]) & (el >= p["elMin_deg"])
    lla = nav.rEst_D_rrm
    T_E2L = bk.TransE2L(lla)
    r = bk.D2E(lla)
    v = vsign * (T_E2L.T @ nav.vEst_L_mps)  # bilens hastighet (ECEF)
    d = S["sv_pos"][sl] - r
    rng = np.linalg.norm(d, axis=1)
    u = d / rng[:, None]              # siktlinje mottaker -> satellitt (ECEF)
    u_ned = u @ T_E2L.T
    cn0_fac = 10.0 ** (np.maximum(p["cn0Ref_dbhz"] - cn0, 0.0) / 20.0)
    sagnac = OMGE * (S["sv_pos"][sl][:, 0] * r[1] - S["sv_pos"][sl][:, 1] * r[0]) / C_MPS
    if geo is not None:  # geometrien gjenbrukes av phase_rows()
        geo.update(sl=sl, rng=rng, sagnac=sagnac, u_ned=u_ned, base=base, sigt=sigt, cn0_fac=cn0_fac)

    ys, Hs, sigs, grp = [], [], [], []
    n_grp = 0
    if p["useCode"]:
        z = S["prc"][sl] - (rng + sagnac)
        ok = base & np.isfinite(z) & (S["pr_unc"][sl] < 50.0)
        i = np.where(ok)[0]
        use_states = False
        if isb is not None and len(i) >= 2:
            # En felles klokke for alle signaltypene; forskyvningen per type er en tilstand (isb.B)
            s_i = sigt[i]
            for s in np.unique(s_i[~isb.isb_init[s_i]]):  # signaltype vi ikke har sett for
                kn = isb.isb_init[s_i]
                c_ref = (np.median(z[i][kn] - isb.B[s_i[kn]]) if kn.any()
                         else np.median(z[i][s_i == np.bincount(s_i).argmax()]))
                isb.init_isb(s, np.median(z[i][s_i == s]) - c_ref)
            zi = z[i] - isb.B[s_i]
            c0 = np.median(zi)
            # Nar mottakerklokken hopper (sett 78 ganger pa en pixel6pro-tur) spriker signaltypene med
            # hundrevis av meter i den epoken. Da holder ikke antakelsen, og epoken behandles som for.
            spread = max(abs(np.median(zi[s_i == s]) - c0) for s in np.unique(s_i))
            use_states = spread <= p["isbGate_m"]
        if use_states:
            ys.append(zi - c0)
            Hrow = np.zeros((len(i), 15))
            Hrow[:, 0:3] = -u_ned[i]
            Hs.append(Hrow)
            sig_i = sig_pr_by_type[s_i] * cn0_fac[i]
            if p["prUncGain"] > 0.0:
                sig_i = np.sqrt(sig_i**2 + (p["prUncGain"] * S["pr_unc"][sl][i])**2)
            sigs.append(sig_i * p["prScale"])
            grp.append(np.full(len(i), n_grp))
            n_grp += 1
            if geo is not None:
                geo.update(c0=c0, code_sig=s_i)
        for s in ([] if use_states else np.unique(sigt[ok])):
            i = np.where(ok & (sigt == s))[0]
            if len(i) < 2:  # en enslig maling gir bare klokkefeilen for sin egen signaltype
                continue
            # Klokkefeilen er hundrevis av km - trekk fra medianen sa tallene blir sma (endrer ikke losningen)
            ys.append(z[i] - np.median(z[i]))
            Hrow = np.zeros((len(i), 15))
            Hrow[:, 0:3] = -u_ned[i]
            Hs.append(Hrow)
            sig_i = sig_pr_by_type[s] * cn0_fac[i]
            if p["prUncGain"] > 0.0:
                sig_i = np.sqrt(sig_i**2 + (p["prUncGain"] * S["pr_unc"][sl][i])**2)
            sigs.append(sig_i * p["prScale"])
            grp.append(np.full(len(i), n_grp))
            n_grp += 1
    if p["useDoppler"]:
        if dop_lag_s != 0.0 and (v_lag_L is not None or state_at_lag):
            v_d = v if state_at_lag else vsign * (T_E2L.T @ v_lag_L)
            sp, sv = S["sv_pos"][sl], S["sv_vel"][sl]
            # Satellittens akselerasjon i ECEF: tyngdekraft + Coriolis + sentrifugal
            om = np.array([0.0, 0.0, OMGE])
            acc = (-3.986004418e14 * sp / np.linalg.norm(sp, axis=1)[:, None]**3
                   - 2.0 * np.cross(om, sv) - np.cross(om, np.cross(om, sp)))
            d_d = (sp + sv * dop_lag_s) - (r if state_at_lag else r + v_d * dop_lag_s)
            u_d = d_d / np.linalg.norm(d_d, axis=1)[:, None]
            zd = S["prrc"][sl] - np.sum(u_d * (sv + acc * dop_lag_s - v_d), axis=1)
        else:
            zd = S["prrc"][sl] - np.sum(u * (S["sv_vel"][sl] - v), axis=1)
        ok = base & np.isfinite(zd) & (S["prr_unc"][sl] < 1.0)
        i = np.where(ok)[0]
        if len(i) >= 4:
            ys.append(zd[i] - np.median(zd[i]))
            Hrow = np.zeros((len(i), 15))
            Hrow[:, 3:6] = -vsign * u_ned[i]
            Hs.append(Hrow)
            sig_d = p["dopSigma_mps"] * cn0_fac[i]
            if p["dopUncGain"] > 0.0:
                sig_d = np.sqrt(sig_d**2 + (p["dopUncGain"] * S["prr_unc"][sl][i])**2)
            sigs.append(sig_d)
            grp.append(np.full(len(i), n_grp))
            n_grp += 1
    if not ys:
        return None
    y, H, sig, grp = np.concatenate(ys), np.vstack(Hs), np.concatenate(sigs), np.concatenate(grp)
    G = np.zeros((len(y), n_grp))
    G[np.arange(len(y)), grp] = 1.0
    return y, H, sig, G


# --- Filter -------------------------------------------------------------------
def _params(S, params):
    p = dict(DEFAULT_PARAMS_TC)
    nav_params = {}
    phone = str(S.get("phone", ""))
    if phone in DOP_SIGMA_BY_PHONE:
        p["dopSigma_mps"] = DOP_SIGMA_BY_PHONE[phone]
    for key, val in (params or {}).items():
        (p if key in DEFAULT_PARAMS_TC else nav_params)[key] = val
    if phone in NO_SHARED_PHASE_CLOCK or p["ddPhase"]:
        p["sharedPhaseClock"] = False
    return p, nav_params


def end_epoch(P):
    """Siste epoke der bilen kjorer og WLS-posisjonen er gyldig - startpunktet for bakoverkjoringen
    (tilsvarer start_ep i sdc2023.prepare, sett fra slutten av turen).
    Startposisjonen og -farten seedes rett inn i filteret, sa de ma passe med naboepokene: pa
    2023-09-06-18-04-us-ca/sm-s908b var WLS-posisjonen pa siste epoke ~940 km feil og farten 87 m/s,
    og bakoverkjoringen kom seg aldri inn igjen."""
    v = P["v_dop_ned"]
    speed = np.hypot(v[:, 0], v[:, 1])
    speed_med = pd.Series(speed).rolling(3, center=True, min_periods=1).median().to_numpy()
    r = P["rB"][:, P["i_gnss"]].T
    ok_r = np.isfinite(r[:, 0])
    xyz = np.full((len(r), 3), np.nan)
    xyz[ok_r] = np.array([bk.D2E(x) for x in r[ok_r]])
    # avvik fra medianen av de 11 epokene rundt (posisjonen flytter seg <~ 200 m pa 5 s ved motorveifart)
    med = pd.DataFrame(xyz).rolling(11, center=True, min_periods=3).median().to_numpy()
    pos_ok = np.linalg.norm(xyz - med, axis=1) < 200.0
    ok = ((speed_med >= sdc.MIN_START_SPEED_MPS) & np.isfinite(speed) & ok_r & pos_ok
          & (np.abs(speed - speed_med) < 2.0))
    idx = np.where(ok)[0]
    return int(idx[-1]) if len(idx) else None


def run_pass(P, S, params=None, t_max_s=None, direction=1):
    """En gjennomkjoring av det tett koblede filteret, forover (direction=1) eller bakover (-1) i tid.

    Bakover brukes samme filter pa dataene i omvendt rekkefolge. I omvendt tid er posisjon og
    akselerasjon uendret, mens hastighet og vinkelhastighet skifter fortegn: gyromalingene snus,
    og filterets hastighetstilstand er den negative av bilens hastighet. Bakoverkjoringen starter
    pa siste epoke der bilen kjorer og gar helt til forste GNSS-epoke, sa den dekker ogsa tiden
    for bilen begynner a kjore.
    """
    p, nav_params = _params(S, params)
    sig_pr_by_type = np.array([PR_SIGMA_M.get(str(s), PR_SIGMA_DEFAULT_M) for s in S["sig_names"]])
    fwd = direction > 0
    vsign = 1.0 if fwd else -1.0

    t_all, wB, aB, rB, vB = P["t_all"], P["wB"], P["aB"], P["rB"], P["vB"]
    zuptB = P.get("zuptB")
    n, i_gnss, n_ep = len(t_all), P["i_gnss"], len(P["i_gnss"])
    ep_of_idx = np.full(n, -1)
    ep_of_idx[i_gnss] = np.arange(n_ep)
    ep0 = P["start_ep"] if fwd else end_epoch(P)
    vEst = np.full((3, n), np.nan)
    sEst = np.full((3, n), np.nan)
    rEst = np.full((3, n), np.nan)
    r_ep = np.full((n_ep, 3), np.nan)        # posisjon [rad, rad, m] etter maleoppdatering, per GNSS-epoke
    P_ep = np.full((n_ep, 3, 3), np.nan)     # tilhorende kovarians for posisjonen (NED, m^2)
    out = dict(vEst=vEst, sEst=sEst, rEst=rEst, r_ep=r_ep, P_ep=P_ep, t_start=P["t_gnss"][P["start_ep"]],
               end_idx=n, n_meas=0, n_down=0, n_phase=0, n_amb_reset=0)
    if ep0 is None:
        return out
    start_idx = i_gnss[ep0]
    t_start = P["t_gnss"][P["start_ep"]]
    if fwd:
        end_idx = n if t_max_s is None else int(np.searchsorted(t_all, t_start + t_max_s))
        steps = range(start_idx, end_idx)
        out["end_idx"] = end_idx
    else:
        steps = range(start_idx, i_gnss[0] - 1, -1)
    # Forsinkelse i Doppler for denne telefonmodellen (bare negative verdier handteres)
    dop_lag_s = min(float(P.get("dop_lag_s", 0.0)), 0.0)

    nav = NavEKF15()
    for key, val in nav_params.items():
        setattr(nav, key, val)
    nav.Configure()
    near = (t_all >= t_all[start_idx] - 1.0) & (t_all <= t_all[start_idx] + 1.0)
    v0 = vB[:, start_idx].copy()
    # Kursen settes fra bilens hastighet; bakover snus hastighetstilstanden etterpa
    nav.Initialize(vsign * wB[:, near].mean(axis=1), aB[:, near].mean(axis=1), rB[:, start_idx].copy(), v0.copy())
    nav.vEst_L_mps = vsign * v0

    use_isb = p["isbStates"] and p["useCode"]
    n_isb = len(S["sig_names"]) if use_isb else 0
    amb = PhaseStates(n_isb, p["isbInitSigma_m"]**2) if (p["usePhase"] or use_isb) else None
    t_prev_ep = None
    pending = []  # bakover: Doppler-malinger som venter pa at filteret nar tidspunktet de gjelder for
    n_meas = n_down = n_phase = 0

    def update(y, H, sig, G, robust, PH, code_sig=None):
        nonlocal n_meas, n_down, n_phase
        if amb is None or len(amb.B) == 0:
            a_, b_ = robust_update(nav, y, H, sig, G, robust, p["robustK"], p["robustIter"], p["robustHard"])
        else:
            # Felles oppdatering av navigasjonstilstandene, signalforskyvningene og ambiguitetene
            mb, m0 = len(amb.B), len(y)
            Ha = np.zeros((m0, mb))
            if code_sig is not None:  # pseudoavstandene star forst i y
                Ha[np.arange(len(code_sig)), code_sig] = 1.0
            H = np.hstack((H, Ha))
            if PH is not None:
                yp, Hpn, Hpa, sigp, grpp, ngp = PH
                g0 = G.shape[1]
                G = np.hstack((G, np.zeros((m0, ngp))))
                Gp = np.zeros((len(yp), g0 + ngp))
                # grp < 0: fasen deler klokkeparameter med pseudoavstanden (kolonne 0)
                Gp[np.arange(len(yp)), np.where(grpp < 0, 0, g0 + grpp)] = 1.0
                y, sig = np.concatenate((y, yp)), np.concatenate((sig, sigp))
                H, G = np.vstack((H, np.hstack((Hpn, Hpa)))), np.vstack((G, Gp))
                robust = np.concatenate((robust, np.ones(len(yp), dtype=bool)))
                n_phase += len(yp)
            Pf = np.block([[nav.P, amb.Pnb], [amb.Pnb.T, amb.Pbb]])
            x, Pn, infl = robust_solve(Pf, y, H, sig, G, robust, p["robustK"], p["robustIter"], p["robustHard"])
            nav.P, amb.Pnb, amb.Pbb = Pn[:15, :15], Pn[:15, 15:], Pn[15:, 15:]
            nav.ApplyCorrection(x[:15])
            amb.B = amb.B + x[15:]
            if PH is not None:
                # fasemalinger som matte vektes kraftig ned er trolig uoppdagede brudd: start pa nytt neste epoke
                bad = np.where(infl[m0:] > 100.0)[0]
                if len(bad):
                    amb.last_t[np.argmax(Hpa[bad], axis=1)] = -1e9
            a_, b_ = len(y), int((infl > 1.0).sum())
        n_meas += a_
        n_down += b_
        nav.sEst_BL_rad = bk.Quat2Euler(nav.qEst_BL)

    for i in steps:
        try:
            # Bare tidsoppdatering (IMU) her - maleoppdateringen gjor vi selv under
            if fwd:
                nav.Update(False, wB[:, i], aB[:, i], None, None, t_all[i] - t_all[i - 1])
            elif i != start_idx:
                nav.Update(False, -wB[:, i + 1], aB[:, i + 1], None, None, t_all[i + 1] - t_all[i])
            if amb is not None and len(amb.B) and (fwd or i != start_idx):  # bakover tas ingen IMU-steg i forste epoke
                amb.Pnb = nav.PHI @ amb.Pnb  # ambiguitetene er konstante; krysskovariansen folger navigasjonstilstandene
            while pending and t_all[i] <= pending[0][0]:
                _, kd = pending.pop(0)
                Md = sat_measurements(nav, S, kd, dict(p, useCode=False), sig_pr_by_type, dop_lag_s, None, None, vsign, True)
                if Md is not None:
                    update(*Md, np.ones(len(Md[0]), dtype=bool), None)
            k = ep_of_idx[i]
            if k >= 0:
                v_lag, p_k = None, p
                if dop_lag_s < 0.0:
                    if fwd:
                        j = int(np.searchsorted(t_all, t_all[i] + dop_lag_s))
                        if j >= start_idx and np.isfinite(vEst[0, j]):
                            v_lag = vsign * vEst[:, j]
                    else:  # bakover: legg inn Doppler nar filteret nar t + lag
                        p_k = dict(p, useDoppler=False)
                        pending.append((t_all[i] + dop_lag_s, k))
                geo = {}
                if amb is not None and len(amb.B) and t_prev_ep is not None:
                    q = np.full(len(amb.B), p["ambQ_m"]**2)
                    q[:amb.n0] = p["isbQ_m"]**2
                    amb.Pbb = amb.Pbb + np.diag(q * abs(t_all[i] - t_prev_ep))
                    t_prev_ep = t_all[i]
                M = sat_measurements(nav, S, k, p_k, sig_pr_by_type, dop_lag_s, v_lag, geo, vsign,
                                     isb=amb if use_isb else None)
                is_zupt = zuptB is not None and zuptB[i]
                PH = None
                if amb is not None and geo:
                    if p["usePhase"]:
                        PH = phase_rows(S, geo, p, amb, t_all[i])
                    t_prev_ep = t_all[i]
                if M is not None or is_zupt or PH is not None:
                    y, H, sig, G = M if M is not None else (np.zeros(0), np.zeros((0, 15)), np.zeros(0), np.zeros((0, 0)))
                    robust = np.ones(len(y), dtype=bool)
                    if is_zupt:  # bilen star stille: v = 0 med stram stoy (se sdc2023.prepare)
                        Hz = np.zeros((3, 15))
                        Hz[:, 3:6] = np.eye(3)
                        y = np.concatenate((y, -nav.vEst_L_mps))
                        H = np.vstack((H, Hz))
                        sig = np.concatenate((sig, np.full(3, sdc.ZUPT_V_NOISE_MPS)))
                        G = np.vstack((G, np.zeros((3, G.shape[1]))))
                        robust = np.concatenate((robust, np.zeros(3, dtype=bool)))
                    update(y, H, sig, G, robust, PH, geo.get("code_sig") if M is not None else None)
                r_ep[k], P_ep[k] = nav.rEst_D_rrm, nav.P[0:3, 0:3]
            vEst[:, i], sEst[:, i], rEst[:, i] = vsign * nav.vEst_L_mps, nav.sEst_BL_rad, nav.rEst_D_rrm
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(rEst[0, i]):
            break
    out.update(n_meas=n_meas, n_down=n_down, n_phase=n_phase, n_amb_reset=amb.n_reset if amb is not None else 0)
    return out


def residuals(P, S, est):
    """Avvik per maling mot en losning fra run_pass(): pseudoavstand [m] og Doppler [m/s], og
    epokenummeret til hver maling. Mottakerklokken (median per epoke) og en fast forskyvning per
    signaltype er trukket fra. NaN der losningen mangler."""
    n = len(S["prc"])
    rp, rd, ep = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int)
    ig = P["i_gnss"]
    for k in range(len(ig)):
        a, b = S["ep_start"][k], S["ep_start"][k + 1]
        ep[a:b] = k
        lla = est["r_ep"][k]
        if b - a < 5 or not np.isfinite(lla[0]):
            continue
        T_E2L = bk.TransE2L(lla)
        r = bk.D2E(lla)
        v = T_E2L.T @ est["vEst"][:, ig[k]]
        sp = S["sv_pos"][a:b]
        d = sp - r
        rng = np.linalg.norm(d, axis=1)
        u = d / rng[:, None]
        z = S["prc"][a:b] - rng - OMGE * (sp[:, 0] * r[1] - sp[:, 1] * r[0]) / C_MPS
        ok = (S["cn0"][a:b] >= 20.0) & (S["el"][a:b] >= 10.0) & np.isfinite(z)
        if ok.sum() >= 4:
            rp[a:b] = z - np.median(z[ok])
        zd = S["prrc"][a:b] - np.sum(u * (S["sv_vel"][a:b] - v), axis=1)
        okd = ok & np.isfinite(zd)
        if okd.sum() >= 4:
            rd[a:b] = zd - np.median(zd[okd])
    for s in np.unique(S["sig"]):
        m = (S["sig"] == s) & np.isfinite(rp)
        if m.any():
            rp[m] -= np.median(rp[m])
    return rp, rd, ep


def prefilter(S, rp, rd, ep, thr_p, thr_d):
    """Fjern (NaN) malinger som avviker mer enn tersklene. Epoker der over halvparten avviker rores
    ikke: da er det klokken som hopper eller losningen som er feil, ikke satellittene.
    Merk: er losningen bare litt feil (noen meter, typisk i starten for filteret har funnet seg til rette),
    er det ofte under halvparten som avviker, og da fjernes gode malinger. Se kommentaren ved nPass."""
    bp, bd = np.abs(rp) > thr_p, np.abs(rd) > thr_d
    n_ep = int(ep.max()) + 1
    cnt = np.maximum(np.bincount(ep, minlength=n_ep), 1)
    bp &= (np.bincount(ep, weights=bp, minlength=n_ep) / cnt < 0.5)[ep]
    bd &= (np.bincount(ep, weights=bd, minlength=n_ep) / cnt < 0.5)[ep]
    S2 = dict(S)
    S2["prc"] = np.where(bp, np.nan, S["prc"])
    S2["prrc"] = np.where(bd, np.nan, S["prrc"])
    return S2


def run_filter_tc(P, S, params=None, t_max_s=None):
    """Kjor NavEKF15 tett koblet forover over turen. params overstyrer DEFAULT_PARAMS_TC og
    NavEKF15-attributter (stoyparametre for IMU-en). Med nPass > 1 siles malingene mot forrige
    rundes losning mellom gjennomkjoringene (alltid fra de opprinnelige malingene)."""
    p, _ = _params(S, params)
    est = run_pass(P, S, params, t_max_s, direction=1)
    for _ in range(int(p["nPass"]) - 1):
        rp, rd, ep = residuals(P, S, est)
        est = run_pass(P, prefilter(S, rp, rd, ep, p["prefilterP_m"], p["prefilterD_mps"]), params, t_max_s, direction=1)
    return est


def combine(P, fwd, bwd, max_diff_m=50.0):
    """Sla sammen forover- og bakoverlosningen per GNSS-epoke, vektet med de inverse kovariansene
    (Motooka 2026, lign. 21): den av de to som er sikrest pa et gitt tidspunkt teller mest.
    Der bare den ene finnes, brukes den. Returnerer posisjon [rad, rad, m] per epoke."""
    n_ep = len(P["i_gnss"])
    r = np.full((n_ep, 3), np.nan)
    for k in range(n_ep):
        f_ok, b_ok = np.isfinite(fwd["r_ep"][k, 0]), np.isfinite(bwd["r_ep"][k, 0])
        if f_ok and b_ok:
            rf, rb = fwd["r_ep"][k], bwd["r_ep"][k]
            d = bk.TransE2L(rf) @ (bk.D2E(rb) - bk.D2E(rf))  # bakover minus forover, i NED [m]
            if np.linalg.norm(d) > max_diff_m or not np.isfinite(bwd["P_ep"][k]).all():
                r[k] = rf  # en av dem har divergert (sett nar bakoverkjoringen startet feil): stol pa forover
                continue
            x = fwd["P_ep"][k] @ np.linalg.solve(fwd["P_ep"][k] + bwd["P_ep"][k], d)
            Rew, Rns = bk.EarthRad(rf[0])
            r[k] = [rf[0] + x[0] / (Rns + rf[2]), rf[1] + x[1] / ((Rew + rf[2]) * np.cos(rf[0])), rf[2] - x[2]]
        elif f_ok or b_ok:
            r[k] = fwd["r_ep"][k] if f_ok else bwd["r_ep"][k]
    return r


def run_smoother_tc(P, S, params=None, n_pass=1):
    """Tett koblet filter kjort bade forover og bakover, slatt sammen med combine().
    Resultatet har samme form som fra run_filter_tc() og kan gis rett til sdc2023.evaluate();
    posisjonen finnes bare pa GNSS-epokene.

    n_pass > 1: som nPass i run_filter_tc(), men malingene siles mot den GLATTEDE losningen fra
    forrige runde. Den er bedre enn forover alene, saerlig i starten av turen der forover-filteret
    ennå ikke har funnet seg til rette (kjent svakhet ved to runder, se nPass).
    7 treningsturer med base, median score: forover to runder 1.34, glattet en runde 0.91,
    glattet to runder 0.86 m."""
    def once(Sx):
        fwd = run_pass(P, Sx, params, None, 1)
        bwd = run_pass(P, Sx, params, None, -1)
        r = combine(P, fwd, bwd)
        rEst = np.full_like(fwd["rEst"], np.nan)
        rEst[:, P["i_gnss"]] = r.T
        return dict(fwd, rEst=rEst, r_ep=r, fwd=fwd, bwd=bwd)

    est = once(S)
    if n_pass > 1:
        p, _ = _params(S, params)
        for _ in range(n_pass - 1):
            rp, rd, ep = residuals(P, S, est)
            est = once(prefilter(S, rp, rd, ep, p["prefilterP_m"], p["prefilterD_mps"]))
    return est
