import prodlift as lift

df = lift.data.load("prop99")
df["start"] = (df.State == "California").astype(int) * 1989
panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="start")
study = lift.Study(panel, question="California Proposition 99", assignment="single_event")
study.plan()
study.declare("synth.sdid")
result = study.run()
study.refute()
study.report("report.html", format="html")
