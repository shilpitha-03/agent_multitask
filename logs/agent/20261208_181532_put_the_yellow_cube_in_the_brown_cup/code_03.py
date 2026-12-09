look("home_look")
r = search("yellow cube")
print(r.get("found"), r.get("xyz_mm"), r.get("check"), r.get("pose"))
if r.get("found") and r["check"]["ok"]:
    k = pick("yellow cube")
    print(k)
    if k == "picked":
        p = place_in(destination_for("yellow cube"))
        print(p)
        if p == "placed":
            print(verify_in("brown cup", "yellow cube"))
