#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHIMÈRE · Déchiffreur — canal retour
────────────────────────────────────
Lancer :  python chimere_dechiffreur.py
Python 3.8+ avec Tkinter (inclus sur Windows/macOS ; Linux : sudo apt install python3-tk)
Aucune dépendance externe. Le mot de passe est demandé à l'ouverture.
Collez le bloc -----BEGIN CHIMERE----- … -----END CHIMERE----- : le texte clair
apparaît automatiquement, après vérification du scellement HMAC.
Compatible avec chimere_chiffreur.py (même noyau CHIMÈRE v1).
"""

import sys, re, math, time, struct, zlib, hmac, hashlib, base64, secrets
import threading, queue, unicodedata, collections
from array import array
import tkinter as tk
from tkinter import ttk, filedialog, font as tkfont

# ═══════════════════════════════════════════════════════════════════════════
#  NOYAU CRYPTO CHIMÈRE v1  (section strictement identique dans les 2 applis)
# ═══════════════════════════════════════════════════════════════════════════

MAGIC = b"CHM1"
KDF_SCRYPT, KDF_PBKDF2 = 1, 2
SCRYPT_N, SCRYPT_R, SCRYPT_P = 1 << 15, 8, 1          # 32 Mo de mémoire
PBKDF2_ROUNDS = 600_000

class ChimError(Exception):
    """Erreur lisible, en français, destinée à l'interface."""

def derive_master(password, salt, kdf=None):
    """scrypt → 128 octets → 4 sous-clés maîtresses de 32 octets."""
    pw = unicodedata.normalize("NFC", password).encode("utf-8")
    if kdf is None:
        kdf = KDF_SCRYPT if hasattr(hashlib, "scrypt") else KDF_PBKDF2
    if kdf == KDF_SCRYPT:
        if not hasattr(hashlib, "scrypt"):
            raise ChimError("scrypt indisponible ici — Python 3.8+ (OpenSSL 1.1+) requis.")
        dk = hashlib.scrypt(pw, salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
                            dklen=128, maxmem=96 * 1024 * 1024)
    else:
        dk = hashlib.pbkdf2_hmac("sha512", pw, salt, PBKDF2_ROUNDS, dklen=128)
    return kdf, tuple(dk[i:i + 32] for i in range(0, 128, 32))

def _subkeys(master, nonce):
    tags = (b"perm", b"fa", b"fb", b"scel")
    return tuple(hmac.new(m, b"CHIM1/" + t + b"/" + nonce, hashlib.sha512).digest()[:32]
                 for m, t in zip(master, tags))

class Flux:
    """Flux pseudo-aléatoire : HMAC-SHA512 en mode compteur (PRF éprouvée)."""
    __slots__ = ("key", "prefix", "ctr", "buf", "pos")
    def __init__(self, key, nonce, tag):
        self.key = key
        self.prefix = b"CHIM1/" + tag + b"/" + nonce
        self.ctr = 0; self.buf = b""; self.pos = 64
    def bloc(self):
        d = hmac.new(self.key, self.prefix + struct.pack(">Q", self.ctr),
                     hashlib.sha512).digest()
        self.ctr += 1
        return d
    def octets(self, n):
        out = bytearray()
        while len(out) < n:
            if self.pos >= len(self.buf):
                self.buf = self.bloc(); self.pos = 0
            t = min(n - len(out), len(self.buf) - self.pos)
            out.extend(self.buf[self.pos:self.pos + t]); self.pos += t
        return bytes(out)
    def u32s(self):
        while True:
            yield from struct.unpack(">16I", self.bloc())

def _permutation(n, flux):
    """Fisher-Yates secret sur toutes les positions (tirage sans biais)."""
    idx = array("I", range(n))
    if idx.itemsize < 4:
        idx = array("L", range(n))
    tirage = flux.u32s()
    for i in range(n - 1, 0, -1):
        masque = (1 << i.bit_length()) - 1
        while True:
            j = next(tirage) & masque
            if j <= i:
                break
        idx[i], idx[j] = idx[j], idx[i]
    return idx

def seal(plaintext, master, kdf, salt):
    """Compression → bourrage aléatoire → permutation secrète → double hélice
    (XOR flux A, puis addition mod 256 flux B) → scellement HMAC (encrypt-then-MAC)."""
    nonce = secrets.token_bytes(16)
    kp, ka, kb, km = _subkeys(master, nonce)
    comp = zlib.compress(plaintext.encode("utf-8"), 9)
    h = secrets.token_bytes(1)[0] & 31
    body = bytes([h]) + secrets.token_bytes(h) + struct.pack(">I", len(comp)) + comp
    body += secrets.token_bytes((-len(body)) % 48)
    idx = _permutation(len(body), Flux(kp, nonce, b"perm"))
    melange = bytes(body[i] for i in idx)
    fa = Flux(ka, nonce, b"fa").octets(len(body))
    fb = Flux(kb, nonce, b"fb").octets(len(body))
    ct = bytes(((p ^ a) + b) & 255 for p, a, b in zip(melange, fa, fb))
    head = MAGIC + bytes([kdf]) + salt + nonce
    mac = hmac.new(km, head + ct, hashlib.sha512).digest()[:32]
    return head + ct + mac

def unseal(payload, master):
    if len(payload) < 117 or payload[:4] != MAGIC:
        raise ChimError("Ce texte n'est pas un message CHIMÈRE (en-tête invalide).")
    kdf = payload[4]; salt = payload[5:21]; nonce = payload[21:37]
    ct = payload[37:-32]; mac = payload[-32:]
    kp, ka, kb, km = _subkeys(master, nonce)
    attendu = hmac.new(km, payload[:-32], hashlib.sha512).digest()[:32]
    if not hmac.compare_digest(mac, attendu):
        raise ChimError("Scellement invalide : mot de passe erroné ou message altéré.")
    fa = Flux(ka, nonce, b"fa").octets(len(ct))
    fb = Flux(kb, nonce, b"fb").octets(len(ct))
    melange = bytes(((c - b) & 255) ^ a for c, a, b in zip(ct, fa, fb))
    idx = _permutation(len(ct), Flux(kp, nonce, b"perm"))
    body = bytearray(len(ct))
    for pos, i in enumerate(idx):
        body[i] = melange[pos]
    off = 1 + body[0]
    if off + 4 > len(body):
        raise ChimError("Message corrompu (bourrage).")
    ln = struct.unpack(">I", bytes(body[off:off + 4]))[0]
    comp = bytes(body[off + 4:off + 4 + ln])
    if len(comp) != ln:
        raise ChimError("Message corrompu (longueur).")
    try:
        d = zlib.decompressobj()
        pt = d.decompress(comp, 64 * 1024 * 1024)
        if d.unconsumed_tail or not d.eof:
            raise ChimError("Message trop volumineux (> 64 Mo décompressé).")
    except zlib.error:
        raise ChimError("Message corrompu (compression).")
    try:
        return pt.decode("utf-8"), kdf, salt
    except UnicodeDecodeError:
        raise ChimError("Contenu illisible (encodage).")

def armor(payload, compact=False):
    b = base64.b85encode(payload).decode("ascii")
    if compact:
        return "-----BEGIN CHIMERE----- " + b + " -----END CHIMERE-----"
    lignes = [b[i:i + 76] for i in range(0, len(b), 76)]
    return "-----BEGIN CHIMERE-----\n" + "\n".join(lignes) + "\n-----END CHIMERE-----"

def parse_armor(text):
    m = re.search(r"-----BEGIN CHIMERE-----(.*?)-----END CHIMERE-----", text, re.S)
    raw = m.group(1) if m else text
    raw = re.sub(r"\s+", "", raw)
    try:
        return base64.b85decode(raw)
    except ValueError:
        raise ChimError("Armure Base85 illisible — collez le bloc complet BEGIN/END.")

def fingerprint(salt, master):
    d = hashlib.sha256(b"CHIM1/empreinte/" + salt + master[3]).digest()
    h = d[:4].hex().upper()
    return h[:4] + "·" + h[4:]

# ═══════════════════════════════════════════════════════════════════════════
#  KIT VISUEL CHIMÈRE  (section identique dans les 2 applis)
# ═══════════════════════════════════════════════════════════════════════════

P = {
    "fond": "#0B0E1A", "fond2": "#111527", "carte": "#151B30", "carte2": "#1B2340",
    "bord": "#2A3355", "bord2": "#39456F",
    "texte": "#E9ECFA", "discret": "#99A2C8", "sourdine": "#6F7AA8",
    "violet": "#7C5CFF", "violet2": "#9D82FF", "violet_btn": "#6A48F5", "violet_hov": "#7A5CFF",
    "cyan": "#25D5EE", "ambre": "#FFB454", "vert": "#3AD98F", "rouge": "#FF5470",
    "rose": "#FF6AC1", "sel": "#5B3FD6",
}
F = {}

def nb(n):
    return f"{n:,}".replace(",", " ")

def initialiser_fontes(root):
    fams = set(tkfont.families(root))
    mono = next((f for f in ("Cascadia Code", "Consolas", "Menlo", "SF Mono",
                             "DejaVu Sans Mono", "Liberation Mono", "Courier New")
                 if f in fams), "TkFixedFont")
    ui = next((f for f in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Ubuntu",
                           "DejaVu Sans", "Helvetica") if f in fams), "TkDefaultFont")
    F["titre"]  = tkfont.Font(family=ui, size=20, weight="bold")
    F["titre2"] = tkfont.Font(family=ui, size=13, weight="bold")
    F["ui"]     = tkfont.Font(family=ui, size=10)
    F["ui_b"]   = tkfont.Font(family=ui, size=10, weight="bold")
    F["ui_s"]   = tkfont.Font(family=ui, size=9)
    F["mono"]   = tkfont.Font(family=mono, size=11)
    F["mono_b"] = tkfont.Font(family=mono, size=10, weight="bold")
    F["mono_s"] = tkfont.Font(family=mono, size=9)
    F["mono_xs"]= tkfont.Font(family=mono, size=8)
    F["champ"]  = tkfont.Font(family=mono, size=12)

def styles_ttk(root):
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure("Chim.Vertical.TScrollbar", background=P["bord2"], troughcolor=P["fond2"],
                bordercolor=P["fond2"], lightcolor=P["bord2"], darkcolor=P["bord2"],
                arrowcolor=P["discret"], relief="flat")
    s.map("Chim.Vertical.TScrollbar",
          background=[("pressed", P["violet2"]), ("active", P["violet"])])
    s.layout("Chim.Vertical.TScrollbar",
             [("Vertical.Scrollbar.trough", {"sticky": "ns", "children":
               [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    s.configure("Chim.Horizontal.TProgressbar", troughcolor=P["carte2"],
                background=P["violet"], bordercolor=P["carte2"],
                lightcolor=P["violet2"], darkcolor=P["violet"], thickness=6)

def _lerp_hex(a, b, f):
    ar, ag, ab = int(a[1:3], 16), int(a[3:5], 16), int(a[5:7], 16)
    br, bg, bb = int(b[1:3], 16), int(b[3:5], 16), int(b[5:7], 16)
    return "#%02x%02x%02x" % (round(ar + (br - ar) * f),
                              round(ag + (bg - ag) * f),
                              round(ab + (bb - ab) * f))

def ruban(parent, hauteur=3):
    cv = tk.Canvas(parent, height=hauteur, bg=P["fond"], highlightthickness=0)
    stops = [P["violet"], P["cyan"], P["vert"], P["ambre"], P["rose"]]
    def redessiner(_=None):
        w = cv.winfo_width()
        if w < 10:
            return
        cv.delete("all")
        n = max(w // 2, 2)
        for i in range(n):
            f = i / (n - 1)
            seg = f * (len(stops) - 1)
            k = min(int(seg), len(stops) - 2)
            col = _lerp_hex(stops[k], stops[k + 1], seg - k)
            cv.create_rectangle(i * w / n, 0, (i + 1) * w / n + 1, hauteur,
                                fill=col, outline="")
    cv.bind("<Configure>", redessiner)
    return cv

class Coeur:
    """Battement unique ~20 ips qui anime sceau et voyants."""
    def __init__(self, root):
        self.root = root; self.taches = []; self.actif = True; self.t = 0.0
        self._tick()
    def inscrire(self, fn):
        self.taches.append(fn)
    def _tick(self):
        if not self.actif:
            return
        self.t += 0.05
        for fn in list(self.taches):
            try:
                fn(self.t)
            except tk.TclError:
                self.taches.remove(fn)
        try:
            self.root.after(50, self._tick)
        except tk.TclError:
            pass
    def arreter(self):
        self.actif = False

def dessiner_sceau(cv, t, actif=False, taille=46):
    cv.delete("all")
    c = taille / 2; r = taille * 0.34
    ang = t * (0.9 if actif else 0.22)
    cols = [P["ambre"], P["cyan"], P["violet"]] if actif else [P["violet"], P["cyan"], P["ambre"]]
    hexa = [(c + r * 1.22 * math.cos(-ang * 0.3 + k * math.pi / 3),
             c + r * 1.22 * math.sin(-ang * 0.3 + k * math.pi / 3)) for k in range(6)]
    cv.create_polygon(hexa, outline=P["bord2"], fill="", width=1)
    for k in range(3):
        a0 = (ang if k != 1 else -ang) + k * 2 * math.pi / 3
        tri = [(c + r * math.cos(a0 + j * 2 * math.pi / 3),
                c + r * math.sin(a0 + j * 2 * math.pi / 3)) for j in range(3)]
        cv.create_polygon(tri, outline=cols[k], fill="", width=2)
    pul = 2.3 + (0.9 * math.sin(t * 6) if actif else 0.35 * math.sin(t * 2))
    core = P["ambre"] if actif else P["violet2"]
    cv.create_oval(c - pul, c - pul, c + pul, c + pul, fill=core, outline="")

class Voyant:
    def __init__(self, parent, bg):
        self.cv = tk.Canvas(parent, width=16, height=16, bg=bg, highlightthickness=0)
        self.couleur = P["sourdine"]; self.pulse = False
    def regler(self, couleur, pulse=False):
        self.couleur = couleur; self.pulse = pulse
    def dessiner(self, t):
        self.cv.delete("all")
        if self.pulse:
            r = 5 + 2.4 * (0.5 + 0.5 * math.sin(t * 5))
            self.cv.create_oval(8 - r, 8 - r, 8 + r, 8 + r, outline=self.couleur, width=1)
        self.cv.create_oval(4, 4, 12, 12, fill=self.couleur, outline="")

def bouton(parent, texte, commande, genre="secondaire", police=None):
    cfg = {
        "primaire":   (P["violet_btn"], "#FFFFFF", P["violet_hov"]),
        "secondaire": (P["carte2"], P["texte"], P["bord2"]),
        "fantome":    (P["fond2"], P["discret"], P["carte2"]),
    }[genre]
    bg, fg, hov = cfg
    b = tk.Button(parent, text=texte, command=commande, bg=bg, fg=fg,
                  activebackground=hov, activeforeground=fg, bd=0, relief="flat",
                  highlightthickness=0, padx=14, pady=8, font=police or F["ui_b"],
                  cursor="hand2", takefocus=0,
                  disabledforeground=P["sourdine"])
    b.bind("<Enter>", lambda e: b.configure(bg=hov) if str(b["state"]) != "disabled" else None)
    b.bind("<Leave>", lambda e: b.configure(bg=bg) if str(b["state"]) != "disabled" else None)
    b._bg, b._fg = bg, fg
    return b

def chip(parent, texte, fg=None):
    return tk.Label(parent, text=texte, font=F["mono_s"], fg=fg or P["discret"],
                    bg=P["carte2"], padx=10, pady=5,
                    highlightthickness=1, highlightbackground=P["bord"])

def menu_contextuel(text, lecture_seule=False):
    m = tk.Menu(text, tearoff=0, bg=P["carte2"], fg=P["texte"],
                activebackground=P["sel"], activeforeground="#FFFFFF",
                bd=0, relief="flat", font=F["ui"])
    if not lecture_seule:
        m.add_command(label="Couper", command=lambda: text.event_generate("<<Cut>>"))
    m.add_command(label="Copier", command=lambda: text.event_generate("<<Copy>>"))
    if not lecture_seule:
        m.add_command(label="Coller", command=lambda: text.event_generate("<<Paste>>"))
    m.add_separator()
    m.add_command(label="Tout sélectionner",
                  command=lambda: text.tag_add("sel", "1.0", "end-1c"))
    def popup(e):
        text.focus_set()
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()
    text.bind("<Button-3>", popup)
    text.bind("<Button-2>", popup)

class Panneau:
    def __init__(self, parent, num, titre, accent, lecture=False, wrap="word", action=None):
        self.accent = accent; self.lecture = lecture; self._cbs = []
        self.cadre = tk.Frame(parent, bg=P["carte"], highlightthickness=1,
                              highlightbackground=P["bord"])
        ent = tk.Frame(self.cadre, bg=P["carte2"]); ent.pack(fill="x")
        self.barre = tk.Frame(ent, bg=accent, width=3); self.barre.pack(side="left", fill="y")
        self.badge = tk.Label(ent, text=f"{num:02d}", font=F["mono_b"], fg=accent,
                              bg=P["carte2"], padx=9, pady=7)
        self.badge.pack(side="left")
        tk.Label(ent, text=titre, font=F["ui_b"], fg=P["texte"],
                 bg=P["carte2"]).pack(side="left")
        self.compteur = tk.Label(ent, text="0 car", font=F["mono_s"], fg=P["discret"],
                                 bg=P["carte2"], padx=10)
        self.compteur.pack(side="right")
        if action:
            lbl, cmd = action
            tk.Button(ent, text=lbl, command=cmd, bg=P["carte2"], fg=P["discret"],
                      activebackground=P["bord2"], activeforeground=P["texte"],
                      bd=0, relief="flat", highlightthickness=0, padx=8, pady=3,
                      font=F["mono_s"], cursor="hand2", takefocus=0).pack(side="right", pady=4)
        zone = tk.Frame(self.cadre, bg=P["carte"]); zone.pack(fill="both", expand=True)
        self.text = tk.Text(zone, bg=P["carte"], fg=P["texte"], font=F["mono"], wrap=wrap,
                            bd=0, highlightthickness=0, padx=14, pady=12,
                            insertbackground=P["cyan"], insertwidth=2,
                            selectbackground=P["sel"], selectforeground="#FFFFFF",
                            undo=not lecture, autoseparators=True,
                            spacing1=1, spacing3=4, height=8)
        sb = ttk.Scrollbar(zone, orient="vertical", style="Chim.Vertical.TScrollbar",
                           command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        if lecture:
            self.text.configure(state="disabled")
        menu_contextuel(self.text, lecture)
        def tout_sel(e):
            e.widget.tag_add("sel", "1.0", "end-1c")
            return "break"
        self.text.bind("<Control-a>", tout_sel)
        self.text.bind("<Control-A>", tout_sel)
        self.text.bind("<<Modified>>", lambda e: self._modifie())
        self.text.bind("<FocusIn>", lambda e: self.cadre.configure(highlightbackground=self.accent))
        self.text.bind("<FocusOut>", lambda e: self.cadre.configure(highlightbackground=P["bord"]))
    def _maj_compteur(self):
        self.compteur.configure(text=nb(len(self.lire())) + " car")
    def _modifie(self):
        if self.text.edit_modified():
            self.text.edit_modified(False)
            self._maj_compteur()
            for cb in self._cbs:
                cb()
    def sur_modification(self, cb):
        self._cbs.append(cb)
    def lire(self):
        return self.text.get("1.0", "end-1c")
    def ecrire(self, txt, notifier=False):
        if self.lecture:
            self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        if txt:
            self.text.insert("1.0", txt)
        if self.lecture:
            self.text.configure(state="disabled")
        self.text.edit_modified(False)
        self._maj_compteur()
        self.text.yview_moveto(0)
        if notifier:
            for cb in self._cbs:
                cb()
    def effacer(self):
        if self.lecture:
            self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        if self.lecture:
            self.text.configure(state="disabled")
            self.text.edit_modified(False)
            self._maj_compteur()
    def set_accent(self, c):
        self.accent = c
        self.barre.configure(bg=c)
        self.badge.configure(fg=c)

def _dans_tri(px, py, pts):
    (x1, y1), (x2, y2), (x3, y3) = pts
    d1 = (px - x2) * (y1 - y2) - (x1 - x2) * (py - y2)
    d2 = (px - x3) * (y2 - y3) - (x2 - x3) * (py - y3)
    d3 = (px - x1) * (y3 - y1) - (x3 - x1) * (py - y1)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))

def icone_app(root):
    img = tk.PhotoImage(width=32, height=32)
    tris = []
    for k in range(3):
        a = k * 2 * math.pi / 3 - math.pi / 2
        tris.append([(16 + 13 * math.cos(a + j * 2 * math.pi / 3),
                      16 + 13 * math.sin(a + j * 2 * math.pi / 3)) for j in range(3)])
    cols = [P["violet"], P["cyan"], P["ambre"]]
    for y in range(32):
        for x in range(32):
            c = None
            for k, pts in enumerate(tris):
                if _dans_tri(x + 0.5, y + 0.5, pts):
                    c = cols[k]
            if c:
                img.put(c, (x, y))
    root.iconphoto(True, img)
    return img

def force_mdps(pw):
    if not pw:
        return -1, "—", 0
    pool = 0
    if re.search(r"[a-z]", pw): pool += 26
    if re.search(r"[A-Z]", pw): pool += 26
    if re.search(r"[0-9]", pw): pool += 10
    if re.search(r"[^a-zA-Z0-9]", pw): pool += 33
    bits = len(pw) * math.log2(max(pool, 2))
    if re.search(r"(.)\1{2,}", pw):
        bits *= 0.75
    if bits < 36:   return 0, "faible", bits
    if bits < 60:   return 1, "correct", bits
    if bits < 90:   return 2, "solide", bits
    return 3, "excellent", bits

def dialogue_mot_de_passe(root, mode, on_ok):
    """Coffre d'ouverture : modal, sombre, animé. Le chiffreur exige confirmation
    + jauge de force et dérive scrypt séance tenante ; le déchiffreur garde le
    mot de passe en RAM et dérivera à la réception du premier message."""
    dlg = tk.Toplevel(root)
    dlg.withdraw()
    dlg.title("CHIMÈRE · Coffre d'ouverture")
    dlg.configure(bg=P["fond"])
    dlg.resizable(False, False)
    coeur = Coeur(dlg)

    haut = tk.Frame(dlg, bg=P["fond"]); haut.pack(fill="x", padx=26, pady=(22, 0))
    sceau = tk.Canvas(haut, width=56, height=56, bg=P["fond"], highlightthickness=0)
    sceau.pack(side="left", padx=(0, 14))
    coeur.inscrire(lambda t: dessiner_sceau(sceau, t, False, 56))
    tb = tk.Frame(haut, bg=P["fond"]); tb.pack(side="left", fill="x", expand=True)
    tk.Label(tb, text="CHIMÈRE", font=F["titre"], fg=P["texte"], bg=P["fond"]).pack(anchor="w")
    st = "Chiffreur — forge de messages scellés" if mode == "chiffreur" \
         else "Déchiffreur — chambre de descellement"
    tk.Label(tb, text=st, font=F["ui_s"], fg=P["violet2"], bg=P["fond"]).pack(anchor="w")
    ruban(dlg).pack(fill="x", padx=26, pady=(14, 14))

    desc = ("Ce mot de passe scelle tous vos messages. Il n'est jamais écrit sur disque : "
            "retenez-le, aucun retour en arrière n'est possible."
            if mode == "chiffreur" else
            "Entrez le mot de passe utilisé lors du chiffrement. L'empreinte de session "
            "s'affichera après le premier message descellé.")
    tk.Label(dlg, text=desc, font=F["ui"], fg=P["discret"], bg=P["fond"],
             wraplength=410, justify="left").pack(anchor="w", padx=30, pady=(0, 12))

    var1 = tk.StringVar(); var2 = tk.StringVar(); voir = tk.BooleanVar(value=False)
    tk.Label(dlg, text="MOT DE PASSE", font=F["mono_s"], fg=P["discret"],
             bg=P["fond"]).pack(anchor="w", padx=30)
    e1 = tk.Entry(dlg, textvariable=var1, show="●", font=F["champ"], bg=P["carte2"],
                  fg=P["texte"], insertbackground=P["cyan"], relief="flat",
                  highlightthickness=1, highlightbackground=P["bord"],
                  highlightcolor=P["violet"], selectbackground=P["sel"],
                  selectforeground="#FFFFFF")
    e1.pack(fill="x", padx=30, pady=(4, 8), ipady=8)

    e2 = None; lbl_match = None; jauge = None; lbl_force = None
    if mode == "chiffreur":
        tk.Label(dlg, text="CONFIRMATION", font=F["mono_s"], fg=P["discret"],
                 bg=P["fond"]).pack(anchor="w", padx=30, pady=(4, 0))
        e2 = tk.Entry(dlg, textvariable=var2, show="●", font=F["champ"], bg=P["carte2"],
                      fg=P["texte"], insertbackground=P["cyan"], relief="flat",
                      highlightthickness=1, highlightbackground=P["bord"],
                      highlightcolor=P["violet"], selectbackground=P["sel"],
                      selectforeground="#FFFFFF")
        e2.pack(fill="x", padx=30, pady=(4, 4), ipady=8)
        lbl_match = tk.Label(dlg, text=" ", font=F["ui_s"], fg=P["vert"], bg=P["fond"])
        lbl_match.pack(anchor="w", padx=30)
        jauge = tk.Canvas(dlg, height=6, bg=P["fond"], highlightthickness=0)
        jauge.pack(fill="x", padx=30, pady=(8, 2))
        lbl_force = tk.Label(dlg, text="—", font=F["mono_s"], fg=P["discret"], bg=P["fond"])
        lbl_force.pack(anchor="w", padx=30)

    tk.Checkbutton(dlg, text="Afficher le mot de passe", variable=voir,
                   command=lambda: (e1.configure(show="" if voir.get() else "●"),
                                    e2.configure(show="" if voir.get() else "●") if e2 else None),
                   bg=P["fond"], fg=P["discret"], activebackground=P["fond"],
                   activeforeground=P["texte"], selectcolor=P["carte2"], font=F["ui_s"],
                   bd=0, highlightthickness=0, cursor="hand2", anchor="w").pack(anchor="w", padx=28, pady=(6, 0))

    lbl_err = tk.Label(dlg, text=" ", font=F["ui_s"], fg=P["rouge"], bg=P["fond"],
                       wraplength=410, justify="left")
    lbl_err.pack(anchor="w", padx=30, pady=(8, 0))
    prog = ttk.Progressbar(dlg, style="Chim.Horizontal.TProgressbar",
                           mode="indeterminate", maximum=100)
    q = queue.Queue()

    def maj_force(*_):
        if mode != "chiffreur":
            return
        score, mot, bits = force_mdps(var1.get())
        jauge.delete("all")
        w = max(jauge.winfo_width(), 410)
        cols = [P["rouge"], P["ambre"], P["vert"], P["vert"]]
        for k in range(4):
            x0 = k * w / 4 + 2; x1 = (k + 1) * w / 4 - 2
            jauge.create_rectangle(x0, 0, x1, 6,
                                   fill=cols[score] if 0 <= score >= k else P["carte2"],
                                   outline="")
        lbl_force.configure(text=(f"{mot} · ~{bits:.0f} bits" if var1.get() else "—"),
                            fg=cols[score] if score >= 0 else P["discret"])
        p1, p2 = var1.get(), var2.get()
        lbl_match.configure(text="✓ identiques" if p1 and p1 == p2 else " ",
                            fg=P["vert"])
        lbl_err.configure(text=" ")
    if mode == "chiffreur":
        var1.trace_add("write", maj_force)
        var2.trace_add("write", maj_force)
    else:
        var1.trace_add("write", lambda *_: lbl_err.configure(text=" "))

    def quitter():
        coeur.arreter()
        root.destroy()

    def soumettre(_=None):
        lbl_err.configure(text=" ")
        pw = var1.get()
        if not pw:
            lbl_err.configure(text="Un mot de passe est requis.")
            return
        if mode == "chiffreur":
            if len(pw) < 8:
                lbl_err.configure(text="Au moins 8 caractères (12 et plus, ou une phrase, est recommandé).")
                return
            if pw != var2.get():
                lbl_err.configure(text="Les deux mots de passe diffèrent.")
                return
            btn.configure(state="disabled", text="Dérivation scrypt…")
            e1.configure(state="disabled"); e2.configure(state="disabled")
            prog.pack(fill="x", padx=30, pady=(8, 0)); prog.start(12)
            salt = secrets.token_bytes(16)
            def travail():
                try:
                    kdf, master = derive_master(pw, salt)
                    q.put(("ok", kdf, master, fingerprint(salt, master)))
                except Exception as ex:
                    q.put(("err", str(ex)))
            threading.Thread(target=travail, daemon=True).start()
            def scruter():
                try:
                    try:
                        res = q.get_nowait()
                    except queue.Empty:
                        dlg.after(40, scruter)
                        return
                    prog.stop(); prog.pack_forget()
                    if res[0] == "err":
                        btn.configure(state="normal", text="Déverrouiller l'atelier")
                        e1.configure(state="normal"); e2.configure(state="normal")
                        lbl_err.configure(text=res[1])
                        return
                    coeur.arreter()
                    dlg.grab_release(); dlg.destroy()
                    on_ok(pw, res[1], res[2], salt, res[3])
                except tk.TclError:
                    pass
            dlg.after(40, scruter)
        else:
            coeur.arreter()
            dlg.grab_release(); dlg.destroy()
            on_ok(pw)

    btn = bouton(dlg, "Déverrouiller l'atelier" if mode == "chiffreur" else "Ouvrir le canal",
                 soumettre, "primaire")
    btn.pack(fill="x", padx=30, pady=(14, 6), ipady=4)
    tk.Label(dlg, text="Astuce : une phrase longue vaut mieux qu'un mot compliqué.",
             font=F["ui_s"], fg=P["sourdine"], bg=P["fond"]).pack(padx=30, pady=(0, 18))

    dlg.bind("<Return>", soumettre)
    dlg.bind("<Escape>", lambda e: quitter())
    dlg.protocol("WM_DELETE_WINDOW", quitter)
    dlg.update_idletasks()
    w, h = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
    x = (dlg.winfo_screenwidth() - w) // 2
    y = max((dlg.winfo_screenheight() - h) // 2 - 30, 20)
    dlg.geometry(f"+{x}+{y}")
    dlg.deiconify()
    dlg.attributes("-topmost", True)
    dlg.after(250, lambda: dlg.attributes("-topmost", False))
    dlg.grab_set()
    e1.focus_set()
    if mode == "chiffreur":
        maj_force()

def ouvrir_aide(root, mode):
    dlg = tk.Toplevel(root)
    dlg.title("CHIMÈRE · Sous le capot")
    dlg.configure(bg=P["fond"])
    dlg.geometry("680x600")
    dlg.minsize(520, 420)
    dlg.transient(root)
    ruban(dlg).pack(fill="x")
    tk.Label(dlg, text="La Chimère — construction cryptographique v1", font=F["titre2"],
             fg=P["texte"], bg=P["fond"]).pack(anchor="w", padx=20, pady=(14, 8))
    zone = tk.Frame(dlg, bg=P["fond"]); zone.pack(fill="both", expand=True, padx=20)
    txt = tk.Text(zone, bg=P["carte"], fg=P["texte"], font=F["ui"], wrap="word",
                  bd=0, highlightthickness=1, highlightbackground=P["bord"],
                  padx=16, pady=14, spacing3=5, selectbackground=P["sel"],
                  selectforeground="#FFFFFF")
    sb = ttk.Scrollbar(zone, orient="vertical", style="Chim.Vertical.TScrollbar",
                       command=txt.yview)
    txt.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y"); txt.pack(side="left", fill="both", expand=True)
    txt.tag_configure("h", font=F["ui_b"], foreground=P["cyan"], spacing1=10)
    txt.tag_configure("s", font=F["mono_s"], foreground=P["violet2"])
    txt.tag_configure("w", foreground=P["ambre"])
    contenu = [
        ("h", "POURQUOI « CHIMÈRE » ?\n"),
        ("", "La chimère est une créature hybride : ce chiffrement superpose plusieurs organismes "
             "cryptographiques en un seul. Le format n'est répertorié nulle part — aucun logiciel "
             "commercial ne sait même reconnaître qu'il s'agit d'un texte chiffré, encore moins "
             "l'attaquer avec ses routines habituelles.\n"),
        ("h", "PIPELINE (canal aller)\n"),
        ("s", "1. NFC → UTF-8 → zlib niveau 9"),
        ("", "  la compression aplatit les statistiques du langage.\n"),
        ("s", "2. Bourrage aléatoire"),
        ("", "  0–31 octets en tête + queue jusqu'au multiple de 48 : la longueur exacte est masquée.\n"),
        ("s", "3. Permutation secrète"),
        ("", "  mélange de Fisher-Yates de toutes les positions, piloté par un flux HMAC-SHA512 "
             "(sous-clé « perm ») — les octets changent de place, pas seulement de valeur.\n"),
        ("s", "4. Double hélice"),
        ("", "  chaque octet est XORé avec le flux A puis additionné modulo 256 avec le flux B : "
             "deux groupes algébriques entrelacés (⊕ puis +₂₅₆).\n"),
        ("s", "5. Scellement encrypt-then-MAC"),
        ("", "  HMAC-SHA512 tronqué à 256 bits sur l'en-tête et le chiffré. Toute altération "
             "ou tout mauvais mot de passe est rejeté avant le moindre déchiffrement.\n"),
        ("s", "6. Armure Base85"),
        ("", "  bloc transportable entre marqueurs BEGIN/END, copiable partout.\n"),
        ("h", "CLÉS\n"),
        ("", "scrypt (N=32768, r=8, p=1 → 32 Mo) étire le mot de passe en 4 sous-clés maîtresses ; "
             "repli PBKDF2-HMAC-SHA512 600 000 itérations si scrypt est indisponible. "
             "Chaque message tire un nonce de 128 bits qui redérive 4 sous-clés éphémères via HMAC. "
             "Le mot de passe ne quitte jamais la mémoire vive.\n"),
        ("h", "CE QUE VOUS POUVEZ VÉRIFIER\n"),
        ("", "• L'empreinte affichée (4 octets) dérive du couple mot de passe + sel : identique dans "
             "les deux applications = même coffre.\n"
             "• Deux chiffrements du même texte donnent des armures différentes (nonce et bourrage "
             "aléatoires) : aucun dictionnaire de correspondances n'est possible.\n"
             "• Un seul caractère modifié dans l'armure → rejet du scellement.\n"),
        ("h", "HONNÊTETÉ CRYPTO\n"),
        ("w", "La composition est originale et non standard ; sa robustesse repose sur des primitives "
              "éprouvées (scrypt, HMAC-SHA512), mais elle n'a pas fait l'objet d'un audit indépendant. "
              "Pour des secrets vitaux, doublez d'une couche auditée (age, GPG).\n"),
        ("", "Mot de passe conseillé : 12 caractères et plus, ou une phrase de 4 mots.\n"),
        ("h", "RACCOURCIS\n"),
        ("s", "Ctrl+Maj+C"), ("", "  copier la sortie\n"),
        ("s", "Ctrl+Maj+X"), ("", "  effacer l'entrée\n"),
        ("s", "Ctrl+Maj+S" if mode == "chiffreur" else "Ctrl+Maj+O"),
        ("", "  exporter l'armure\n" if mode == "chiffreur" else "  ouvrir un fichier d'armure\n"),
        ("s", "Ctrl+A"), ("", "  tout sélectionner · "),
        ("s", "F1"), ("", "  cette fenêtre\n"),
    ]
    for tag, s in contenu:
        txt.insert("end", s, tag if tag else ())
    txt.configure(state="disabled")
    bas = tk.Frame(dlg, bg=P["fond"]); bas.pack(fill="x", padx=20, pady=12)
    bouton(bas, "Fermer", dlg.destroy, "secondaire").pack(side="right")
    dlg.bind("<Escape>", lambda e: dlg.destroy())
    dlg.grab_set()

SPEC = ("NOYAU CHIMÈRE v1 · scrypt 32 Mo → 4 sous-clés · nonce 128 bits/message · "
        "permutation secrète de Fisher-Yates · double hélice XOR ⊕ add₂₅₆ · "
        "scellement HMAC-SHA512-256 · armure Base85")

def centrage(root, w, h):
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(w, sw - 60), min(h, sh - 80)
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - 30, 10)}")
    root.minsize(min(860, sw - 40), min(560, sh - 60))

def dpi_windows():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                import ctypes
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

# ═══════════════════════════════════════════════════════════════════════════
#  APPLICATION : DÉCHIFFREUR
# ═══════════════════════════════════════════════════════════════════════════

class DechiffreurApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("CHIMÈRE · Déchiffreur")
        self.root.configure(bg=P["fond"])
        initialiser_fontes(self.root)
        styles_ttk(self.root)
        self._icone = icone_app(self.root)
        self.pw = None
        self.gen = 0; self.debounce_id = None; self.reflow_id = None; self.flash_id = None
        self.dernier_clair = None
        self.q_jobs = queue.Queue(); self.q_res = queue.Queue()
        self.stop = threading.Event()
        self._etat = "idle"
        self.orient = "horizontal"
        dialogue_mot_de_passe(self.root, "dechiffreur", self._session)
        self.root.mainloop()

    def _session(self, pw):
        self.pw = pw
        self._construire()
        centrage(self.root, 1220, 800)
        self.root.deiconify(); self.root.lift(); self.root.focus_force()
        threading.Thread(target=self._ouvrier, daemon=True).start()
        self.root.after(30, self._poll)
        self.root.after(80, lambda: self._placer_sash(0.5))
        self._statut("idle", "Prêt — collez un bloc CHIMÈRE à gauche, il sera descellé automatiquement.")

    def _construire(self):
        r = self.root
        self.coeur = Coeur(r)
        ent = tk.Frame(r, bg="#141031"); ent.pack(fill="x")
        self.sceau = tk.Canvas(ent, width=46, height=46, bg="#141031", highlightthickness=0)
        self.sceau.pack(side="left", padx=(16, 12), pady=12)
        self.coeur.inscrire(lambda t: dessiner_sceau(
            self.sceau, t, self._etat in ("attente", "travail", "derive")))
        tb = tk.Frame(ent, bg="#141031"); tb.pack(side="left", pady=10)
        ligne = tk.Frame(tb, bg="#141031"); ligne.pack(anchor="w")
        tk.Label(ligne, text="CHIMÈRE", font=F["titre"], fg=P["texte"],
                 bg="#141031").pack(side="left")
        tk.Label(ligne, text="v1", font=F["mono_s"], fg=P["violet2"],
                 bg="#141031", padx=6).pack(side="left", pady=(8, 0))
        tk.Label(tb, text="Déchiffreur — canal retour · le scellement est vérifié avant lecture",
                 font=F["ui_s"], fg=P["discret"], bg="#141031").pack(anchor="w")
        chips = tk.Frame(ent, bg="#141031"); chips.pack(side="right", padx=16)
        self.chip_fp = chip(chips, "EMPREINTE —", P["discret"]); self.chip_fp.pack(side="left", padx=4)
        self.chip_kdf = chip(chips, "KDF —"); self.chip_kdf.pack(side="left", padx=4)
        ruban(r).pack(fill="x")

        barre = tk.Frame(r, bg=P["fond"]); barre.pack(fill="x", padx=14, pady=10)
        bouton(barre, "Coller le message", self.coller, "primaire").pack(side="left", padx=(0, 8))
        self.btn_copier = bouton(barre, "Copier le texte clair", self.copier, "secondaire")
        self.btn_copier.pack(side="left", padx=(0, 8))
        bouton(barre, "Ouvrir…", self.ouvrir_fichier, "secondaire").pack(side="left", padx=(0, 8))
        bouton(barre, "Effacer", self.effacer, "fantome").pack(side="left")
        bouton(barre, "?", lambda: ouvrir_aide(r, "dechiffreur"), "fantome").pack(side="right")

        self.paned = tk.PanedWindow(r, orient="horizontal", sashwidth=7, bg=P["fond"],
                                    bd=0, sashrelief="flat", showhandle=False,
                                    opaqueresize=True)
        self.paned.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        self.p_in = Panneau(self.paned, 1, "MESSAGE CHIMÈRE — collez le bloc ici",
                            P["violet"], wrap="char")
        self.p_out = Panneau(self.paned, 2, "TEXTE DÉCHIFFRÉ", P["sourdine"],
                             lecture=True, wrap="word", action=("copier", self.copier))
        self.paned.add(self.p_in.cadre, stretch="always", minsize=300)
        self.paned.add(self.p_out.cadre, stretch="always", minsize=300)
        self.p_in.sur_modification(self._planifier)

        self.lbl_spec = tk.Label(r, text=SPEC, font=F["mono_xs"], fg=P["discret"],
                                 bg=P["fond"], justify="left", anchor="w")
        self.lbl_spec.pack(fill="x", padx=16, pady=(0, 6))
        tk.Frame(r, bg=P["bord"], height=1).pack(fill="x")
        bas = tk.Frame(r, bg=P["fond2"]); bas.pack(fill="x")
        self.voyant = Voyant(bas, P["fond2"]); self.voyant.cv.pack(side="left", padx=(14, 8), pady=8)
        self.coeur.inscrire(self.voyant.dessiner)
        self.lbl_statut = tk.Label(bas, text=" ", font=F["ui"], fg=P["discret"],
                                   bg=P["fond2"], anchor="w", justify="left")
        self.lbl_statut.pack(side="left", fill="x", expand=True)
        self.lbl_stats = tk.Label(bas, text="—", font=F["mono_s"], fg=P["discret"],
                                  bg=P["fond2"], padx=14)
        self.lbl_stats.pack(side="right")

        r.protocol("WM_DELETE_WINDOW", self.fermer)
        r.bind("<Configure>", self._reflow)
        secours = [("c", self.copier), ("x", self.effacer), ("o", self.ouvrir_fichier)]
        for touche, fn in secours:
            for mod in ("Control", "Command"):
                for cas in (touche, touche.upper()):
                    r.bind_all(f"<{mod}-Shift-{cas}>", lambda e, f=fn: (f(), "break")[1])
        r.bind_all("<F1>", lambda e: ouvrir_aide(r, "dechiffreur"))
        self.p_in.text.focus_set()

    # ── pipeline asynchrone ─────────────────────────────────────────────────
    def _planifier(self):
        if self.debounce_id:
            self.root.after_cancel(self.debounce_id)
        self._statut("attente", "Message reçu — analyse…")
        self.debounce_id = self.root.after(220, self._lancer)

    def _lancer(self):
        self.debounce_id = None
        brut = self.p_in.lire()
        self.gen += 1
        if not brut.strip():
            self.dernier_clair = None
            self.p_out.ecrire("")
            self.p_out.set_accent(P["sourdine"])
            self.chip_fp.configure(text="EMPREINTE —", fg=P["discret"])
            self.chip_kdf.configure(text="KDF —")
            self.lbl_stats.configure(text="—")
            self._statut("idle", "En attente d'un message — collez le bloc CHIMÈRE à gauche.")
            return
        self._statut("travail", "Vérification du scellement…")
        self.q_jobs.put((self.gen, brut))

    def _ouvrier(self):
        cache = collections.OrderedDict()   # (kdf, sel) → sous-clés maîtresses
        while not self.stop.is_set():
            job = self.q_jobs.get()
            try:
                while True:
                    job = self.q_jobs.get_nowait()
            except queue.Empty:
                pass
            if job is None:
                break
            gen, brut = job
            t0 = time.perf_counter()
            master = None; salt = None
            try:
                payload = parse_armor(brut)
                if len(payload) < 117 or payload[:4] != MAGIC:
                    raise ChimError("Ce texte n'est pas un message CHIMÈRE — collez le bloc "
                                    "complet BEGIN/END produit par le chiffreur.")
                kdf = payload[4]; salt = payload[5:21]
                cle = (kdf, salt)
                if cle in cache:
                    master = cache[cle]; cache.move_to_end(cle)
                else:
                    self.q_res.put(("derive", gen))
                    _, master = derive_master(self.pw, salt, kdf)
                    cache[cle] = master
                    if len(cache) > 8:
                        cache.popitem(last=False)
                texte, _, _ = unseal(payload, master)
                self.q_res.put(("ok", gen, texte, fingerprint(salt, master),
                                time.perf_counter() - t0, kdf, len(brut)))
            except ChimError as ex:
                fp = fingerprint(salt, master) if (master and salt) else None
                self.q_res.put(("err", gen, str(ex), fp))
            except Exception as ex:
                self.q_res.put(("err", gen, "Erreur inattendue : " + str(ex), None))

    def _poll(self):
        try:
            try:
                while True:
                    res = self.q_res.get_nowait()
                    if res[1] != self.gen:
                        continue
                    if res[0] == "derive":
                        self._statut("derive", "Dérivation des clés (scrypt, 32 Mo)…")
                    elif res[0] == "ok":
                        _, _, texte, fp, dt, kdf, len_brut = res
                        self.dernier_clair = texte
                        self.p_out.set_accent(P["vert"])
                        apercu = texte if len(texte) <= 600_000 else \
                            texte[:600_000] + "\n… [aperçu tronqué — « Copier » copie le texte complet]"
                        self.p_out.ecrire(apercu)
                        self.chip_fp.configure(text=f"EMPREINTE {fp}", fg=P["vert"])
                        self.chip_kdf.configure(text="SCRYPT 2¹⁵·8·1"
                                                if kdf == KDF_SCRYPT else "PBKDF2 600K")
                        self.lbl_stats.configure(
                            text=f"armure {nb(len_brut)} car · clair {nb(len(texte))} car "
                                 f"· {dt * 1000:.0f} ms")
                        self._statut("succes", f"Scellement vérifié ✓ · {nb(len(texte))} caractères "
                                               f"restitués · empreinte {fp}")
                    else:
                        _, _, msg, fp = res
                        self.dernier_clair = None
                        self.p_out.ecrire("")
                        self.p_out.set_accent(P["rouge"])
                        if fp:
                            self.chip_fp.configure(text=f"EMPREINTE {fp} ≠ ?", fg=P["ambre"])
                            msg += " · comparez l'empreinte avec celle du chiffreur."
                        else:
                            self.chip_fp.configure(text="EMPREINTE —", fg=P["discret"])
                        self.lbl_stats.configure(text="—")
                        self._statut("erreur", msg)
            except queue.Empty:
                pass
            self.root.after(30, self._poll)
        except tk.TclError:
            pass

    # ── actions ─────────────────────────────────────────────────────────────
    def coller(self):
        try:
            brut = self.root.clipboard_get()
        except tk.TclError:
            self._statut("alerte", "Le presse-papiers ne contient pas de texte.")
            return
        self.p_in.ecrire(brut, notifier=True)

    def copier(self):
        if not self.dernier_clair:
            self._statut("alerte", "Aucun texte clair à copier — descellez d'abord un message.")
            return
        self.root.clipboard_clear(); self.root.clipboard_append(self.dernier_clair)
        if self.flash_id:
            self.root.after_cancel(self.flash_id)
        self.btn_copier.configure(text="✓ Copié", fg=P["vert"])
        self.flash_id = self.root.after(
            1200, lambda: self.btn_copier.configure(text="Copier le texte clair",
                                                    fg=self.btn_copier._fg))
        self._statut("succes", f"Texte clair complet copié ({nb(len(self.dernier_clair))} caractères).")

    def ouvrir_fichier(self):
        chemin = filedialog.askopenfilename(
            parent=self.root, title="Ouvrir une armure CHIMÈRE",
            filetypes=[("Message CHIMÈRE", "*.chimere.txt *.txt"), ("Tous les fichiers", "*.*")])
        if not chemin:
            return
        try:
            with open(chemin, "r", encoding="utf-8", errors="replace") as f:
                self.p_in.ecrire(f.read(), notifier=True)
        except OSError as ex:
            self._statut("erreur", f"Lecture impossible : {ex}")

    def effacer(self):
        self.p_in.effacer()

    # ── état, gabarit, fermeture ────────────────────────────────────────────
    def _statut(self, etat, msg):
        self._etat = etat
        couleurs = {"idle": (P["sourdine"], False, P["discret"]),
                    "attente": (P["cyan"], True, P["cyan"]),
                    "travail": (P["cyan"], True, P["cyan"]),
                    "derive": (P["ambre"], True, P["ambre"]),
                    "succes": (P["vert"], False, P["vert"]),
                    "alerte": (P["ambre"], False, P["ambre"]),
                    "erreur": (P["rouge"], False, P["rouge"])}
        c, pulse, fg = couleurs[etat]
        self.voyant.regler(c, pulse)
        self.lbl_statut.configure(text=msg, fg=fg)

    def _reflow(self, event):
        if event.widget is not self.root:
            return
        if self.reflow_id:
            self.root.after_cancel(self.reflow_id)
        self.reflow_id = self.root.after(120, self._reflow_appliquer)

    def _reflow_appliquer(self):
        self.reflow_id = None
        w = self.root.winfo_width()
        self.lbl_spec.configure(wraplength=max(w - 40, 300))
        self.lbl_statut.configure(wraplength=max(w - 420, 240))
        cible = "vertical" if w < 820 else ("horizontal" if w > 900 else self.orient)
        if cible != self.orient:
            self.orient = cible
            try:
                self.paned.configure(orient=cible)
                mini = 150 if cible == "vertical" else 300
                self.paned.paneconfigure(self.p_in.cadre, minsize=mini)
                self.paned.paneconfigure(self.p_out.cadre, minsize=mini)
                self.root.after(60, lambda: self._placer_sash(0.5))
            except tk.TclError:
                pass

    def _placer_sash(self, frac):
        try:
            if self.orient == "horizontal":
                self.paned.sash_place(0, int(self.paned.winfo_width() * frac), 0)
            else:
                self.paned.sash_place(0, 0, int(self.paned.winfo_height() * frac))
        except tk.TclError:
            pass

    def fermer(self):
        self.stop.set()
        self.q_jobs.put(None)
        self.coeur.arreter()
        self.root.destroy()


def main():
    dpi_windows()
    try:
        DechiffreurApp()
    except tk.TclError as ex:
        print("Impossible d'ouvrir l'interface Tk :", ex)
        print("Linux : sudo apt install python3-tk · macOS/Windows : utilisez Python de python.org")
        sys.exit(1)

if __name__ == "__main__":
    main()