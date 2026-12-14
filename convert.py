import pandas as pd

rows = []
for line in open("data.csv", encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("label"):
        continue
    if "\t" in line:                      # anciennes lignes : tabulation
        label, text = line.split("\t", 1)
    else:                                 # nouvelles lignes : virgule
        label, text = line.split(",", 1)
        text = text.strip().strip('"')
    rows.append((label.strip(), text.strip()))

pd.DataFrame(rows, columns=["label", "text"]).to_csv("data.csv", index=False, encoding="utf-8")
print(len(rows), "messages convertis")