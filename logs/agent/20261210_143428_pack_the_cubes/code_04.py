s = search("yellow cube")
print(s.get("found"), s.get("xyz_mm"), s.get("check"), s.get("pose"))
if s.get("found") and s["check"]["ok"]:
    p = pick("yellow cube")
    print(p)
    if p == "picked":
        pl = place_in(destination_for("yellow cube"))
        print(pl)
        if pl == "placed":
            print(verify_in("brown cup", "yellow cube"))
