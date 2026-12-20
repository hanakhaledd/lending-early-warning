# Source: written by notebook 01 (%%writefile parse_defihacklabs.py); copied here unchanged.
"""
Step 1 of the dataset pipeline: parse DeFiHackLabs into a structured incident table.

Input : a local clone of https://github.com/SunWeb3Sec/DeFiHackLabs
Output: incidents_all.csv  (every incident, with parsed metadata)

For every incident we extract (from the README entry + the PoC .sol file header):
  date, name, root-cause title, loss text, PoC file, chain, fork block,
  attack tx hashes, attacker EOAs, attack contracts, vulnerable contracts,
  plus a 'lending_score' from keyword evidence (used in step 2).
"""
import re, sys, csv, glob, os, json

REPO = sys.argv[1] if len(sys.argv) > 1 else "DeFiHackLabs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "incidents_all.csv"

# chain name used by Foundry -> (EVM chainId, explorer domain fragment)
CHAINS = {
    "mainnet": 1, "bsc": 56, "base": 8453, "arbitrum": 42161, "polygon": 137,
    "avalanche": 43114, "optimism": 10, "fantom": 250, "linea": 59144,
    "gnosis": 100, "blast": 81457, "zksync": 324, "sei": 1329,
    "moonriver": 1285, "mantle": 5000, "hyperevm": 999, "citrea": 4114,
}
RPC_HINTS = {"hyperliquid": "hyperevm", "citrea": "citrea"}
EXPLORER_CHAIN = {
    "etherscan.io": "mainnet", "etherscan.com": "mainnet", "bscscan.com": "bsc",
    "basescan.org": "base", "arbiscan.io": "arbitrum", "polygonscan.com": "polygon",
    "snowscan.xyz": "avalanche", "snowtrace.io": "avalanche",
    "optimistic.etherscan.io": "optimism", "ftmscan.com": "fantom",
    "lineascan.build": "linea", "gnosisscan.io": "gnosis", "blastscan.io": "blast",
}

ADDR = r"0x[a-fA-F0-9]{40}"
TXH = r"0x[a-fA-F0-9]{64}"
# lines whose hash is NOT the attack: debugging links, deployments, funding, preparation
# (a "deploy" tx is KEPT: in many exploits the deployment itself runs the attack; treating it as the
#  attack only moves the cutoff earlier, which can never leak information)
TX_EXCLUDE = ["debug", "fund", "setup", "prepar", "approve", "failed attempt", "forta.network"]
# words that mark a front-runner / whitehat / copycat note in a PoC header (used in attacker verification)
ROLE_WORDS = ["whitehat", "white hat", "wihtehat", "front-run", "frontrun", "front run", "mev bot",
              "mev searcher", "searcher", "copycat", "rescue"]

# ---------- 1. README entries ----------
entry_re = re.compile(r"^###\s+(\d{8})\s+(.+?)\s+-\s+(.+)$")
lost_re = re.compile(r"^###\s+Lost\s*:?\s*(.*)$", re.I)
file_re = re.compile(r"\((?:\.\./\.\./)?(src/test/[^)]+?\.sol)\)")

entries = []
readmes = [os.path.join(REPO, "README.md")] + sorted(glob.glob(os.path.join(REPO, "past", "*", "README.md")))
for rd in readmes:
    cur = None
    for line in open(rd, encoding="utf-8", errors="ignore"):
        line = line.rstrip("\n")
        m = entry_re.match(line)
        if m:
            if cur: entries.append(cur)
            cur = {"date": m.group(1), "name": m.group(2).strip(), "title": m.group(3).strip(),
                   "lost": "", "poc_file": ""}
            continue
        if cur is None: continue
        m = lost_re.match(line)
        if m and not cur["lost"]:
            cur["lost"] = m.group(1).strip(); continue
        m = file_re.search(line)
        if m and not cur["poc_file"]:
            cur["poc_file"] = m.group(1)
    if cur: entries.append(cur)

# ---------- 2. PoC header parsing ----------
def resolve_block(src, arg):
    arg = arg.strip()
    if re.fullmatch(r"[\d_]+", arg):
        return int(arg.replace("_", ""))
    if re.fullmatch(r"[A-Za-z_]\w*", arg):  # a named constant, e.g. FORK_BLOCK
        m = re.search(r"\b" + re.escape(arg) + r"\s*=\s*([\d_]+)\s*(?:-\s*([\d_]+))?\s*;", src)
        if m:
            v = int(m.group(1).replace("_", ""))
            if m.group(2): v -= int(m.group(2).replace("_", ""))
            return v
    m = re.fullmatch(r"([\d_]+)\s*-\s*([\d_]+)", arg)
    if m:
        return int(m.group(1).replace("_", "")) - int(m.group(2).replace("_", ""))
    return None  # e.g. forked by tx hash -> resolved later in Colab

def parse_header(path):
    src = open(path, encoding="utf-8", errors="ignore").read()
    # header = the COMMENT lines (// ... and /* ... */ blocks) before the PoC's test contract / setUp
    cut = re.search(r"^\s*contract\s+\w+[^{]*\bis\b[^{]*\{|function\s+setUp\s*\(", src, re.M)
    region = src[: cut.start()] if cut else src[:8000]
    head_lines, in_block = [], False
    for ln in region.splitlines():
        t = ln.strip()
        if in_block:
            head_lines.append(ln)
            if "*/" in t: in_block = False
        elif t.startswith("//"):
            head_lines.append(ln)
        elif t.startswith("/*"):
            head_lines.append(ln); in_block = "*/" not in t
    head = "\n".join(head_lines)
    out = {"chain": "", "fork_block": "", "fork_tx": "", "attack_txs": [], "attacker_eoas": [],
           "attack_contracts": [], "vulnerable_contracts": [], "role_notes": []}
    m = None
    i = src.find("createSelectFork(")
    if i >= 0:  # take the full argument list with balanced parentheses
        j, depth = i + len("createSelectFork("), 1
        while j < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[j], 0); j += 1
        args = src[i + len("createSelectFork("): j - 1]
        mm = re.match(r'\s*"([^"]+)"\s*,\s*(.*)$', args, re.S)
        if mm:
            m = mm
    if m:
        ch = m.group(1)
        if ch.startswith("http"):  # raw RPC URL used instead of an alias
            ch = next((v for k, v in RPC_HINTS.items() if k in ch), "")
        out["chain"] = ch
        arg = m.group(2)
        mtx = re.search(TXH, arg)
        if mtx: out["fork_tx"] = mtx.group(0).lower()
        else:
            b = resolve_block(src, arg)
            if b: out["fork_block"] = b
    # explorer-based chain fallback
    if not out["chain"]:
        m = re.search(r"https?://([a-z.-]+)/(?:tx|address)/", head)
        if m and m.group(1).replace("www.", "") in EXPLORER_CHAIN:
            out["chain"] = EXPLORER_CHAIN[m.group(1).replace("www.", "")]

    prev = ""
    for line in head.splitlines():
        low = line.lower()
        addrs = [a.lower() for a in re.findall(ADDR + r"(?![a-fA-F0-9])", line)]
        txs = [t.lower() for t in re.findall(TXH, line)]
        is_code = line.rstrip().endswith((";", "{", ",")) or re.search(r"\w\s*=\s*0x", line)
        if txs and not is_code and not any(k in low for k in TX_EXCLUDE):
            # a hash counts as an attack tx when its line (or, for a bare hash line, the line above)
            # names a transaction: explorer /tx/ links (etherscan, phalcon, blocksec, tenderly...),
            # or the words tx / transaction / hash / exploit / attack
            ctx = low if re.search(r"/tx/|\btx\d*\b|txid|txs|transaction|hash|exploit|attack", low) else ""
            if not ctx and re.fullmatch(r"\s*(//|\*)?\s*0x[0-9a-f]{64}.*", low) and \
                    re.search(r"\btx\b|txs|transaction|exploit|attack", prev):
                ctx = prev
            if ctx:
                out["attack_txs"] += txs
        if line.strip(): prev = low
        if any(k in low for k in ROLE_WORDS):
            out["role_notes"].append(line.strip()[:200])
        if not addrs:
            continue
        if "attack contract" in low or "attacker contract" in low or "exploit contract" in low \
                or "attacking contract" in low or "malicious contract" in low:
            out["attack_contracts"] += addrs
        elif "attacker" in low or "exploiter" in low or "hacker" in low:
            out["attacker_eoas"] += addrs
        elif "vulnerable" in low or "victim" in low:
            out["vulnerable_contracts"] += addrs
    # attacker addresses declared as code constants before the test contract,
    # e.g. "address constant ATTACKER2 = 0x...;" (each is verified on-chain to be an EOA later)
    for ln in region.splitlines():
        m = re.search(r"\b(attacker|exploiter|hacker)\w*\s*=\s*(?:address\()?(" + ADDR + r")", ln, re.I)
        if m and "contract" not in ln.lower().split("=")[0]:
            out["attacker_eoas"].append(m.group(2).lower())
    for k in ["attack_txs", "attacker_eoas", "attack_contracts", "vulnerable_contracts"]:
        out[k] = list(dict.fromkeys(out[k]))
    out["_src"] = src
    return out

# ---------- 3. lending evidence ----------
NAME_KW = ["lend", "loan", "compound", "aave", "cream", "venus", "fuse", "rari", "hundred",
           "euler", "sonne", "midas", "lodestar", "onyx", "radiant", "agave", "moonwell",
           "inverse", "dforce", "bzx", "fulcrum", "wise", "exactly", "silo", "llamalend",
           "abracadabra", "mim", "cauldron", "liqui", "borrow", "money market", "ctoken",
           "channels", "lava", "orbit", "uwu", "seneca", "prisma", "granary", "hope",
           "iron bank", "ironbank", "strike", "tender", "alkemi", "impermax", "zksync lend",
           "morpho", "spark", "fluid", "dolomite", "kinza", "ola", "paraluni", "qubit"]
CODE_KW = {
    r"\bComptroller\b|\bUnitroller\b|enterMarkets": 3,           # Compound-style money markets
    r"\bborrow\s*\(": 2, r"repayBorrow|liquidateBorrow": 2,
    r"healthFactor|getUserAccountData|liquidationCall": 2,       # Aave-style
    r"\bcToken\b|\bCErc20\b|\bCEther\b|ICToken|ICErc20": 2,
    r"exchangeRateStored|exchangeRateCurrent|getAccountLiquidity": 1,
    r"\bCauldron\b|addCollateral|borrowLimit": 1,
}
def lending_score(e, h):
    text = (e["name"] + " " + e["title"]).lower()
    s, why = 0, []
    if any(k in text for k in ["lend", "borrow", "collateral", "liquidat", "compoundv2", "compound fork",
                                 "ctoken", "money market", "healthfactor", "health factor"]):
        s += 3; why.append("title")
    if any(k in e["name"].lower() for k in NAME_KW):
        s += 2; why.append("name")
    for pat, w in CODE_KW.items():
        if re.search(pat, h.get("_src", "")):
            s += w; why.append(pat.split("|")[0].strip("\\b"))
    return s, ";".join(why)

rows, missing = [], 0
for e in entries:
    path = os.path.join(REPO, e["poc_file"]) if e["poc_file"] else ""
    h = parse_header(path) if path and os.path.exists(path) else {}
    if not h: missing += 1
    sc, why = lending_score(e, h)
    rows.append({
        "incident_id": f'{e["date"]}_{re.sub(r"[^A-Za-z0-9]+", "", e["name"])}',
        "date": e["date"], "name": e["name"], "root_cause": e["title"], "lost": e["lost"],
        "poc_file": e["poc_file"], "chain": h.get("chain", ""),
        "chain_id": CHAINS.get(h.get("chain", ""), ""),
        "fork_block": h.get("fork_block", ""), "fork_tx": h.get("fork_tx", ""),
        "attack_txs": "|".join(h.get("attack_txs", [])),
        "attacker_eoas": "|".join(h.get("attacker_eoas", [])),
        "attack_contracts": "|".join(h.get("attack_contracts", [])),
        "vulnerable_contracts": "|".join(h.get("vulnerable_contracts", [])),
        "role_notes": " || ".join(h.get("role_notes", [])),
        "lending_score": sc, "lending_evidence": why,
    })

# de-duplicate (same incident can appear in main README and a past/ README)
seen, uniq = set(), []
for r in rows:
    key = (r["date"], r["name"].lower(), r["poc_file"])
    if key in seen: continue
    seen.add(key); uniq.append(r)

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(uniq[0].keys()))
    w.writeheader(); w.writerows(uniq)
print(f"entries parsed: {len(uniq)}  (no PoC file found: {missing})  -> {OUT}")
