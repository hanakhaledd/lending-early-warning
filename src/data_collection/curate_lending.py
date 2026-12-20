# Source: written by notebook 01 (%%writefile curate_lending.py); copied here unchanged.
"""
Step 2: manually curated filter of DeFiHackLabs incidents -> lending/borrowing attacks.

Inclusion rule (decided by reading each candidate's name, root cause and PoC header):
  INCLUDE  when the exploited (victim) contract belongs to a lending/borrowing protocol:
           pooled money markets (Compound/Aave forks), CDP / cauldron borrowing,
           isolated lending markets, NFT lending.
  EXCLUDE  tokens/DEXs/yield vaults that only *used* a lending protocol to fund the attack,
           periphery helper contracts, bridges, keeper bots, and unclear cases.

Each included incident gets:
  protocol      - normalised protocol name  (the unit for cross-protocol holdout)
  architecture  - compound_fork | aave_fork | cdp | isolated_market | nft_lending | other_lending
  confidence    - high | medium (medium = borderline, run a sensitivity check without them)
"""
import sys, pandas as pd

IN = sys.argv[1] if len(sys.argv) > 1 else "incidents_all.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "lending_incidents.csv"

# (date, name as in DeFiHackLabs) : (protocol, architecture, confidence)
CURATED = {
 ("20200419", "LendfMe"):                 ("Lendf.Me (dForce)", "compound_fork", "high"),
 ("20200912", "bzx"):                     ("bZx", "other_lending", "high"),
 ("20210830", "Cream Finance"):           ("Cream Finance", "compound_fork", "high"),
 ("20211027", "CreamFinance"):            ("Cream Finance", "compound_fork", "high"),
 ("20211123", "Ploutoz"):                 ("Ploutoz", "compound_fork", "high"),
 ("20220313", "Hundred Finance"):         ("Hundred Finance", "compound_fork", "high"),
 ("20220315", "Agave Finance"):           ("Agave", "aave_fork", "high"),
 ("20220415", "Rikkei Finance"):          ("Rikkei Finance", "compound_fork", "high"),
 ("20220428", "DEUS DAO"):                ("DEUS", "cdp", "medium"),
 ("20220430", "Rari Capital/Fei Protocol"): ("Rari Fuse", "compound_fork", "high"),
 ("20220508", "Fortress Loans"):          ("Fortress Loans", "compound_fork", "high"),
 ("20220616", "InverseFinance"):          ("Inverse Finance", "compound_fork", "high"),
 ("20220626", "XCarnival"):               ("XCarnival", "nft_lending", "high"),
 ("20220710", "Omni NFT"):                ("Omni", "nft_lending", "high"),
 ("20220906", "NXUSD"):                   ("Nereus/NXUSD", "cdp", "high"),
 ("20221024", "Market"):                  ("Market.xyz", "compound_fork", "high"),
 ("20221108", "Kashi"):                   ("Kashi", "cdp", "high"),
 ("20221211", "- Lodestar"):              ("Lodestar", "compound_fork", "high"),
 ("20230111", "- RoeFinance"):            ("Roe Finance", "other_lending", "high"),
 ("20230116", "- MidasCapital"):          ("Midas Capital", "compound_fork", "high"),
 ("20230202", "- BonqDAO"):               ("Bonq", "cdp", "high"),
 ("20230210", "- dForce"):                ("dForce", "compound_fork", "high"),
 ("20230217", "- Platypusdefi"):          ("Platypus", "cdp", "medium"),
 ("20230313", "- EulerFinance"):          ("Euler", "isolated_market", "high"),
 ("20230317", "- ParaSpace NFT"):         ("ParaSpace", "nft_lending", "high"),
 ("20230405", "Sentiment"):               ("Sentiment", "other_lending", "high"),
 ("20230411", "Paribus"):                 ("Paribus", "compound_fork", "high"),
 ("20230415", "HundredFinance"):          ("Hundred Finance", "compound_fork", "high"),
 ("20230427", "Silo finance"):            ("Silo", "isolated_market", "high"),
 ("20230428", "0vix"):                    ("0vix", "compound_fork", "high"),
 ("20230612", "Sturdy Finance"):          ("Sturdy", "aave_fork", "high"),
 ("20230617", "Pawnfi"):                  ("Pawnfi", "nft_lending", "high"),
 ("20230617", "MidasCapitalXYZ"):         ("Midas Capital", "compound_fork", "high"),
 ("20230620", "MIMSpell"):                ("Abracadabra", "cdp", "high"),
 ("20230628", "Themis"):                  ("Themis", "aave_fork", "high"),
 ("20230704", "BaoCommunity"):            ("Bao", "compound_fork", "high"),
 ("20230818", "ExactlyProtocol"):         ("Exactly", "isolated_market", "high"),
 ("20231013", "WiseLending"):             ("Wise Lending", "other_lending", "high"),
 ("20231018", "Hopelend"):                ("HopeLend", "aave_fork", "high"),
 ("20231019", "kTAF"):                    ("kTAF market", "compound_fork", "medium"),
 ("20231101", "OnyxProtocol"):            ("Onyx", "compound_fork", "high"),
 ("20231111", "MahaLend"):                ("MahaLend", "aave_fork", "high"),
 ("20231125", "MetaLend"):                ("MetaLend", "compound_fork", "high"),
 ("20231202", "bZxProtocol"):             ("bZx", "other_lending", "high"),
 ("20231230", "ChannelsFinance"):         ("Channels", "compound_fork", "high"),
 ("20231231", "Channels"):                ("Channels", "compound_fork", "high"),
 ("20240102", "RadiantCapital"):          ("Radiant", "aave_fork", "high"),
 ("20240112", "WiseLending"):             ("Wise Lending", "other_lending", "high"),
 ("20240130", "MIMSpell"):                ("Abracadabra", "cdp", "high"),
 ("20240215", "DualPools"):               ("DualPools", "compound_fork", "high"),
 ("20240223", "BlueberryProtocol"):       ("Blueberry", "compound_fork", "high"),
 ("20240223", "CompoundUni"):             ("Compound", "compound_fork", "high"),
 ("20240228", "Seneca"):                  ("Seneca", "cdp", "medium"),
 ("20240328", "LavaLending"):             ("Lava Lending", "aave_fork", "high"),
 ("20240329", "PrismaFi"):                ("Prisma", "cdp", "medium"),
 ("20240401", "OpenLeverage"):            ("OpenLeverage", "other_lending", "high"),
 ("20240412", "SumerMoney"):              ("Sumer Money", "compound_fork", "high"),
 ("20240514", "Sonne Finance"):           ("Sonne", "compound_fork", "high"),
 ("20240610", "UwULend"):                 ("UwU Lend", "aave_fork", "high"),
 ("20240714", "Minterest"):               ("Minterest", "compound_fork", "high"),
 ("20240816", "Zenterest"):               ("Zenterest", "compound_fork", "high"),
 ("20240920", "Shezmu"):                  ("Shezmu", "cdp", "medium"),
 ("20240926", "OnyxDAO"):                 ("Onyx", "compound_fork", "high"),
 ("20241002", "LavaLending"):             ("Lava Lending", "aave_fork", "high"),
 ("20241013", "MorphoBlue"):              ("Morpho Blue", "isolated_market", "high"),
 ("20241026", "CompoundFork"):            ("CompoundFork (Base)", "compound_fork", "medium"),
 ("20241119", "PolterFinance"):           ("Polter", "aave_fork", "high"),
 ("20250112", "Unilend"):                 ("UniLend", "other_lending", "high"),
 ("20250118", "Paribus"):                 ("Paribus", "compound_fork", "high"),
 ("20250227", "Venus_ZKSync"):            ("Venus", "compound_fork", "high"),
 ("20250407", "AmpKashi"):                ("Kashi", "cdp", "high"),
 ("20250426", "ImpermaxV3"):              ("Impermax", "other_lending", "high"),
 ("20250625", "SiloFinance"):             ("Silo", "isolated_market", "medium"),
 ("20250626", "ResupplyFi"):              ("Resupply", "cdp", "high"),
 ("20250721", "BoJLeverageMarket"):       ("BoJ Leverage Market", "aave_fork", "medium"),
 ("20251004", "MIMSpell3"):               ("Abracadabra", "cdp", "high"),
 ("20251104", "Moonwell"):                ("Moonwell", "compound_fork", "high"),
 ("20260215", "Moonwell"):                ("Moonwell", "compound_fork", "high"),
 ("20260302", "Curve LlamaLend"):         ("Curve LlamaLend", "isolated_market", "high"),
 ("20260310", "AlkemiEarn"):              ("Alkemi", "compound_fork", "high"),
 ("20260315", "Venus THE"):               ("Venus", "compound_fork", "high"),
 ("20260828", "AjnaFinance"):             ("Ajna", "isolated_market", "high"),
 ("20260905", "SecuredFi"):               ("Secured Finance", "other_lending", "high"),
 ("20260909", "ZentraFinance"):           ("Zentra", "aave_fork", "high"),
 ("20260916", "PrimeFinance"):            ("Prime", "other_lending", "medium"),
 ("20261017", "BiFi"):                    ("BiFi", "compound_fork", "high"),
}

d = pd.read_csv(IN, dtype=str)
d["key"] = list(zip(d["date"], d["name"].str.strip()))
keep = d[d["key"].isin(CURATED.keys())].copy()
missing = set(CURATED) - set(keep["key"])
assert not missing, f"curated entries not found in parsed table: {missing}"
keep["protocol"] = keep["key"].map(lambda k: CURATED[k][0])
keep["architecture"] = keep["key"].map(lambda k: CURATED[k][1])
keep["confidence"] = keep["key"].map(lambda k: CURATED[k][2])
keep["name"] = keep["name"].str.strip("- ").str.strip()
keep = keep.drop(columns=["key", "lending_score", "lending_evidence"]).sort_values("date")
keep.to_csv(OUT, index=False)
print(f"{len(keep)} lending incidents, {keep.protocol.nunique()} protocols -> {OUT}")
print(keep.architecture.value_counts().to_string())
