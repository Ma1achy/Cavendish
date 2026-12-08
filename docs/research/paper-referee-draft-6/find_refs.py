"""Look up the works the referee proposes as missing references in Crossref (bibliographic search) and print the
best match so the title, first author, year, journal, volume, pages and DOI can be read against the intended work.
Nothing is trusted from memory: a reference enters the review only if the best match is the intended work."""
import json, urllib.request, urllib.parse, time, sys
Q = [
 ("Fixler Atom interferometer measurement of the Newtonian constant of gravity", 2007),
 ("Rosi Precision measurement of the Newtonian gravitational constant using cold atoms", 2014),
 ("Lamporesi Determination of the Newtonian gravitational constant using atom interferometry", 2008),
 ("Biedermann Testing gravity with cold-atom interferometers", 2015),
 ("Overstreet Observation of a gravitational Aharonov-Bohm effect", 2022),
 ("Asenbaum Phase shift in an atom interferometer due to spacetime curvature across its wave function", 2017),
 ("Dimopoulos General relativistic effects in atom interferometry", 2008),
 ("McGuirk Sensitive absolute-gravity gradiometry using atom interferometry", 2002),
 ("Snadden Measurement of the Earth's gravity gradient with an atom interferometer-based gravity gradiometer", 1998),
 ("Peters High-precision gravity measurements using atom interferometry", 2001),
 ("Dickerson Multiaxis inertial sensing with long-time point source atom interferometry", 2013),
 ("Abe Matter-wave Atomic Gradiometer Interferometric Sensor (MAGIS-100)", 2021),
 ("Canuel Exploring gravity with the MIGA large scale atom interferometer", 2018),
 ("Junca Characterizing Earth gravity field fluctuations with the MIGA antenna", 2019),
 ("Harms Terrestrial gravity fluctuations", 2015),
 ("Singh Guptasarma New method for fast computation of gravity and magnetic anomalies from arbitrary polyhedra", 2001),
 ("Pohanka Optimum expression for computation of the gravity field of a homogeneous polyhedral body", 1988),
 ("Hamayun Prutkin Tenzer The optimum expression for the gravitational potential of polyhedral bodies having a linearly varying density distribution", 2009),
 ("Waldvogel The Newtonian potential of a homogeneous cube", 1979),
 ("Shewchuk Adaptive precision floating-point arithmetic and fast robust geometric predicates", 1997),
 ("Higham Accuracy and Stability of Numerical Algorithms", 2002),
 ("Hogan Johnson Kasevich Light-pulse atom interferometry", 2008),
 ("Storey Cohen-Tannoudji The Feynman path integral approach to atomic interferometry", 1994),
 ("Hogan Kasevich Atom-interferometric gravitational-wave detection using heterodyne laser links", 2016),
 ("Zhan ZAIGA: Zhaoshan long-baseline atom interferometer gravitation antenna", 2020),
]
for q, y in Q:
    url = "https://api.crossref.org/works?rows=2&query.bibliographic=" + urllib.parse.quote(q) + "&filter=from-pub-date:%d,until-pub-date:%d" % (y - 1, y + 1)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-referee-check/1.0"}), timeout=30) as r:
                items = json.load(r)["message"]["items"]
            break
        except Exception as ex:
            time.sleep(4 * (attempt + 1)); items = []
    print("Q:", q[:90], y)
    for it in items[:2]:
        a = (it.get("author") or [{}])[0].get("family", "?")
        print("   %s | %s | %s %s %s | doi %s" % (a, (it.get("title") or ["?"])[0][:90], (it.get("container-title") or ["?"])[0][:30], it.get("volume", ""), it.get("page", it.get("article-number", "")), it.get("DOI")))
    time.sleep(1.0)
